"""Training labels from original OSM objects and native six-layer raster.

Instances retain OSM way/relation identities. Raster connected components are
not physical instances. Directions are source-way tangents, not lane traffic
directions. Vertex labels are explicitly raster-contour polygon approximations.
"""

import copy
import io
import re
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from .geometry import latlon_to_xy


def identified_constructor(native, osm, flinger, config):
    class Identified(native.Constructor):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.identified = []

        def construct_line(self, line, inners, outers):
            nb, nr = len(self.buildings), len(self.roads.roads)
            super().construct_line(line, inners, outers)
            source = dict(source_type="relation" if hasattr(line, "members") else "way",
                source_id=int(line.id_), tags=dict(line.tags),
                outer_latlon=[[list(n.coordinates) for n in ring] for ring in outers],
                inner_latlon=[[list(n.coordinates) for n in ring] for ring in inners])
            self.identified.extend(("building", obj, source) for obj in self.buildings[nb:])
            self.identified.extend(("road", obj, source) for obj in self.roads.roads[nr:])

    result = Identified(osm_data=osm, flinger=flinger,
        extractor=native.ShapeExtractor(native.workspace.ICONS_PATH, native.workspace.ICONS_CONFIG_PATH),
        configuration=config)
    result.construct()
    return result


def instance_mask(native, obj, kind, flinger, config, heading, indices):
    shape = indices.shape[:2]
    svg = native.svgwrite.Drawing(None, flinger.size)
    if kind == "building":
        obj.draw(svg, flinger, config.use_building_colors)
    else:
        if obj.is_transition:
            return np.zeros(shape, bool)
        obj.draw(svg, True); obj.draw(svg, False)
        obj.draw_lanes(svg, obj.matcher.border_color)
    svg.elements = [element for element in svg.elements if native.checkColor(native.COLORS[kind])(element)]
    if not svg.elements:
        return np.zeros(shape, bool)
    for element in svg.elements:
        element.rotate(360 - heading, tuple(flinger.size / 2))
    png = native.cairosvg.svg2png(bytestring=svg.tostring(), output_width=flinger.size[0], output_height=flinger.size[1])
    alpha = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3] != 0
    return alpha[indices[..., 1], indices[..., 0]]


def native_path(road):
    path = road.line.get_path(road.placement_offset)
    numbers = [float(v) for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?", path)]
    points = np.asarray(numbers).reshape(-1, 2)
    if path.rstrip().endswith("Z") and not np.allclose(points[0], points[-1]):
        points = np.concatenate([points, points[:1]])
    return points


def tangent_bins(points, native_xy, heading):
    shape = native_xy.shape[:2]
    vec = np.diff(points, axis=0)
    keep = np.square(vec).sum(1) > 1e-12
    start, vec = points[:-1][keep], vec[keep]
    if not len(vec):
        return np.zeros(shape, np.uint8), np.ones(shape, bool)
    angle = np.deg2rad(360 - heading)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated = vec @ rotation.T
    angles = np.arctan2(rotated[:, 0], -rotated[:, 1]) % (2 * np.pi)
    bins, ambiguous = [], []
    # Bound memory for long OSM ways and the larger surround grid.
    for position in np.array_split(native_xy.reshape(-1, 2), max(1, int(np.ceil(np.prod(shape) / 2048)))):
        delta = position[:, None] - start[None]
        fraction = np.clip((delta * vec[None]).sum(-1) / np.square(vec).sum(1), 0, 1)
        dist = np.linalg.norm(delta - fraction[..., None] * vec[None], axis=-1)
        nearest = dist.argmin(1)
        axial = abs(((angles[None] - angles[nearest, None] + np.pi / 2) % np.pi) - np.pi / 2)
        ambiguous.append(((dist <= dist.min(1)[:, None] + .5) & (axial > np.deg2rad(15))).any(1))
        bins.append(((np.floor(angles[nearest] / (2 * np.pi) * 36 + .5).astype(int) % 36) + 1).astype(np.uint8))
    return np.concatenate(bins).reshape(shape), np.concatenate(ambiguous).reshape(shape)


def partition(masks, semantic, support):
    masks = np.asarray(masks, bool) if masks else np.zeros((0, *semantic.shape), bool)
    count = masks.sum(0)
    labels = np.where(count == 1, masks.argmax(0) + 1, 0).astype(np.int64) if len(masks) else np.zeros(semantic.shape, np.int64)
    valid = support & (((count == 1) & semantic) | ((count == 0) & ~semantic))
    labels[~valid] = -1
    return labels, valid, count


def vertex_heatmaps(target, support, sigma=5.0, epsilon=1.0):
    import cv2
    h, w = target.shape[-2:]
    rr, cc = np.indices((h, w))
    heat = np.zeros(target.shape, np.float32)
    counts = []
    for channel, mask in enumerate(target):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        count = 0
        for contour in contours:
            if len(contour) < 3:
                continue
            for col, row in cv2.approxPolyDP(contour, epsilon, True)[:, 0]:
                # Crop/FOV boundaries are not real object corners. The input
                # target is full-grid (unmasked), so FOV cuts never enter here.
                if min(row, col, h - 1 - row, w - 1 - col) <= 1:
                    continue
                heat[channel] = np.maximum(heat[channel], np.exp(-((rr-row)**2 + (cc-col)**2)/(2*sigma*sigma)))
                count += 1
        counts.append(count)
    valid = support.copy()
    valid[:, :2] = False; valid[:, -2:] = False
    valid[:, :, :2] = False; valid[:, :, -2:] = False
    return heat, valid, counts


def source_stars(roads, geo, grid, support, bins=16, max_length=4.):
    """Shared OSM-node graph junctions, without invented mask skeleton nodes."""
    adjacency, coords = {}, {}
    for road in roads:
        nodes = list(road.nodes)
        for node in nodes:
            coords[int(node.id_)] = list(node.coordinates)
        for a, b in zip(nodes, nodes[1:]):
            a, b = int(a.id_), int(b.id_)
            if a != b:
                adjacency.setdefault(a, set()).add(b)
                adjacency.setdefault(b, set()).add(a)
    if not coords:
        return [], dict(source_nodes=0, junctions=0, ambiguous_bins=0)
    keys = list(coords)
    xy_values = latlon_to_xy(np.asarray([coords[key] for key in keys]), geo)
    xy = dict(zip(keys, xy_values))
    h, w = support.shape
    def rc(point):
        return np.array([grid["origin_row"] - point[1] / grid["resolution"],
                         grid["origin_col"] + point[0] / grid["resolution"]])
    def inside(point):
        row, col = np.rint(rc(point)).astype(int)
        return 0 <= row < h and 0 <= col < w and bool(support[row, col])
    output, ambiguity = [], 0
    for node in sorted(adjacency):
        if len(adjacency[node]) < 3 or not inside(xy[node]):
            continue
        center = xy[node]
        vectors = np.zeros((bins, 2), np.float32)
        presence = np.zeros(bins, np.float32)
        valid = np.array([inside(center + max_length*np.array([np.sin(b*2*np.pi/bins), np.cos(b*2*np.pi/bins)]))
                          for b in range(bins)])
        vector_valid = np.zeros(bins, bool)
        counts = np.zeros(bins, int)
        for first in sorted(adjacency[node]):
            previous, current, remaining = node, first, max_length
            endpoint = center.copy()
            visited = {node}
            while current not in visited:
                visited.add(current)
                delta = xy[current] - xy[previous]
                length = np.linalg.norm(delta)
                if length >= remaining and length > 0:
                    endpoint = xy[previous] + delta * remaining / length
                    break
                endpoint = xy[current]
                remaining -= length
                following = adjacency.get(current, set()) - {previous}
                if len(adjacency.get(current, ())) != 2 or not following:
                    break
                previous, current = current, next(iter(following))
            delta = endpoint - center
            if np.linalg.norm(delta) < 1e-6:
                continue
            b = int(np.floor(np.arctan2(delta[0], delta[1]) % (2*np.pi) / (2*np.pi) * bins + .5)) % bins
            counts[b] += 1
            presence[b] = 1
            vectors[b] = [-delta[1], delta[0]]
            vector_valid[b] = inside(endpoint)
        bad = counts > 1
        ambiguity += int(bad.sum())
        valid[bad] = False; vector_valid[bad] = False
        output.append(dict(source_node_id=node, center_rc=rc(center).tolist(),
            branch_presence=presence.tolist(), branch_valid=valid.tolist(),
            vector_m=vectors.tolist(), vector_valid=(vector_valid & valid).tolist()))
    return output, dict(source_nodes=len(coords), junctions=len(output), ambiguous_bins=ambiguity)


def extract(native, osm_path, bbox, heading, points, rendered, target, support, geo, grid, vertex_sigma_m=2.5):
    osm = native.OSMData()
    osm.parse_osm(ET.fromstring(osm_path.read_bytes()), parse_nodes=True, parse_relations=True, parse_ways=True)
    config = native.MapConfiguration(native.Scheme.from_file(native.STYLE))
    flinger = native.MercatorFlinger(native.BoundaryBox(*bbox), rendered["metadata"]["zoom_level"], osm.equator_length)
    constructor = identified_constructor(native, osm, flinger, config)
    native_xy = np.stack([flinger.fling(point) for point in points.reshape(-1, 2)]).reshape(*target.shape[-2:], 2)
    masks, sources, road_objects = {"road": [], "building": []}, {"road": [], "building": []}, []
    directions, ambiguous = [], []
    for kind, obj, identity in constructor.identified:
        if kind == "road":
            if obj.is_area or obj.get_color() != native.colour.Color(native.COLORS["road"]):
                continue
            road_objects.append(obj)
        mask = instance_mask(native, obj, kind, flinger, config, heading, rendered["target_source_pixel_indices_xy"])
        if not mask.any():
            continue
        record = copy.deepcopy(identity)
        record.update(local_id=len(masks[kind]) + 1, source_key=f"{identity['source_type']}/{identity['source_id']}",
            pixel_count=int(mask.sum()), partial_observation=bool((mask & ~support[0]).any()))
        if kind == "road":
            direction, bad = tangent_bins(native_path(obj), native_xy, heading)
            directions.append(direction); ambiguous.append(bad)
            record["placement_offset_native_pixels"] = float(obj.placement_offset)
        masks[kind].append(mask); sources[kind].append(record)
    arrays, audit = {}, {}
    for kind, channel in [("road", 0), ("building", 3)]:
        labels, valid, count = partition(masks[kind], target[channel], support[0])
        arrays[kind + "_instance"] = labels
        arrays[kind + "_instance_valid"] = valid
        audit[kind] = dict(instances=len(masks[kind]), overlap_ignored=int(((count > 1)&support[0]).sum()),
            gt_without_source=int((target[channel]&support[0]&(count == 0)).sum()),
            uniquely_attributed=int(((labels > 0)&support[0]).sum()))
    fwd = np.zeros(target.shape[-2:], np.int64)
    direction_valid = arrays["road_instance_valid"].copy()
    for local_id, (direction, bad) in enumerate(zip(directions, ambiguous), 1):
        chosen = arrays["road_instance"] == local_id
        fwd[chosen] = direction[chosen]
        direction_valid[chosen & bad] = False
    fwd[~direction_valid] = 0
    arrays.update(road_direction_fwd=fwd, road_direction_bwd=np.where(fwd > 0, (fwd - 1 + 18) % 36 + 1, 0),
                  direction_valid=direction_valid)
    sigma_pixels = vertex_sigma_m / grid["resolution"]
    heat, valid, counts = vertex_heatmaps(target, support, sigma=sigma_pixels)
    arrays.update(vertex_heatmap=heat, vertex_valid=valid, star_valid=support.copy())
    stars, star_audit = source_stars(road_objects, geo, grid, support[0])
    audit.update(stars=star_audit, vertex_counts=counts,
        vertex_policy=f"full native six-layer contour, approxPolyDP epsilon1px, Gaussian sigma{sigma_pixels:g}px; crop vertices excluded",
        direction_policy="OSM source-way tangent, paired opposite 36 bins; not lane direction; ambiguous overlaps ignored",
        building_policy="native FLAT building ways/relations; holes retained; building:part-only objects may be absent",
        instance_policy="actual native object source IDs; no connected component instance synthesis")
    return arrays, dict(instances=sources, stars=stars, audit=audit)
