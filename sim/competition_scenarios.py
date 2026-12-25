# SPDX-License-Identifier: Apache-2.0
"""Build diagnostic/variable-layout MJCFs using the distributed physics assets.

Generated XMLs are local tests, not the hidden competition course. Geometry is
only available to the simulator/evaluator; the navigator receives sensor frames.
"""
from __future__ import annotations

import copy
import json
import math
import numbers
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def _absolute_files(root, directory):
    compiler = root.find('compiler')
    meshdir = directory / (compiler.get('meshdir', '') if compiler is not None else '')
    texturedir = directory / (compiler.get('texturedir', '') if compiler is not None else '')
    for item in root.iter():
        if 'file' in item.attrib:
            base = meshdir if item.tag == 'mesh' else texturedir if item.tag == 'texture' else directory
            item.set('file', str((base/item.get('file')).resolve()))
    if compiler is not None:
        compiler.attrib.pop('meshdir', None)
        compiler.attrib.pop('texturedir', None)


def _obstacle_vertices(path):
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    points = []
    for i in range(m.ngeom):
        if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = m.geom_dataid[i]
            start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
            v = m.mesh_vert[start:start+count]
            points.append(v @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i])
        else:
            extent = np.asarray(m.geom_size[i])
            if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE:
                extent = np.repeat(extent[0], 3)
            points.append(np.array([[x, y, z] for x in (-extent[0], extent[0])
                                    for y in (-extent[1], extent[1]) for z in (-extent[2], extent[2])]) @ d.geom_xmat[i].reshape(3, 3).T+d.geom_xpos[i])
    return np.vstack(points)


def _base_scene(resource_root):
    path = Path(resource_root)/'robot/go2/physics/go2.xml'
    root = ET.parse(path).getroot()
    _absolute_files(root, path.parent)
    key = root.find('keyframe')
    if key is not None:
        root.remove(key)
    root.find('option').set('timestep', '.002')
    root.find('option').set('solver', 'Newton')
    root.find('option').set('iterations', '50')
    root.find('option').set('ls_iterations', '10')
    world = root.find('worldbody')
    ET.SubElement(world, 'geom', name='local_floor', type='plane', size='20 20 .1',
                  rgba='.45 .46 .43 1', friction='.9 .02 .001', condim='3')
    ET.SubElement(world, 'light', pos='0 0 8', dir='0 0 -1', directional='true')
    return root


def _merge_obstacle(root, path, pos, yaw=0., namespace=''):
    source = ET.parse(path).getroot()
    _absolute_files(source, Path(path).parent)
    # Namespacing permits repeated source assets without sharing collision names.
    named = {x.get('name'): namespace+x.get('name') for x in source.iter() if x.get('name')}
    for x in source.iter():
        for attr in ('name', 'mesh', 'material', 'texture', 'joint', 'site', 'body'):
            if x.get(attr) in named:
                x.set(attr, named[x.get(attr)])
    asset = root.find('asset')
    if source.find('asset') is not None:
        for item in source.find('asset'):
            asset.append(copy.deepcopy(item))
    wrapper = ET.SubElement(root.find('worldbody'), 'body', name=namespace+'placement',
                            pos=' '.join(map(str, pos)), quat=f'{math.cos(yaw/2)} 0 0 {math.sin(yaw/2)}')
    for item in source.find('worldbody'):
        wrapper.append(copy.deepcopy(item))


def make_diagnostic_scene(resource_root, kind, output):
    root = _base_scene(resource_root)
    meta = {'kind': kind, 'start': [0., 0., .4, 0.], 'goal': [3., 0.],
            'claim': 'local_official_asset_diagnostic_not_full_course'}
    if kind not in ('stand', 'straight', 'turn'):
        path = Path(resource_root)/'obstacles'/kind/'model.xml'
        vertices = _obstacle_vertices(path)
        span = np.ptp(vertices, axis=0)
        yaw = -math.pi/2 if span[1] > span[0] else 0.
        rot = np.array([[math.cos(yaw), -math.sin(yaw), 0.], [math.sin(yaw), math.cos(yaw), 0.], [0., 0., 1.]])
        transformed = vertices @ rot.T
        lo, hi = transformed.min(0), transformed.max(0)
        pos = np.array([1.-lo[0], -(hi[1]+lo[1])/2, -lo[2]])
        _merge_obstacle(root, path, pos, yaw, namespace='test_')
        # Tunnel3 depends on a missing east-side wall in the standalone asset.
        # Do not synthesize that closure: the limitation is preserved in metadata.
        meta.update(obstacle_bounds=[(lo+pos).tolist(), (hi+pos).tolist()],
                    goal=[float(hi[0]+pos[0]+1.), 0.], asset=str(path.resolve()),
                    standalone_tunnel3_missing_course_wall=(kind == 'tunnel_3'))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(output, encoding='utf-8', xml_declaration=True)
    output.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    return meta


def _layout_seed(layout_id, split):
    """Reserve disjoint 100,000-seed intervals for the two layout splits."""
    if split not in ('development', 'holdout'):
        raise ValueError(split)
    if isinstance(layout_id, bool) or not isinstance(layout_id, numbers.Integral):
        raise TypeError('layout_id must be an integer, excluding bool')
    if not 0 <= layout_id < 100000:
        raise ValueError('layout_id must satisfy 0 <= layout_id < 100000')
    return (810000 if split == 'holdout' else 710000)+int(layout_id)


def make_variable_layout(resource_root, layout_id, output, split='holdout'):
    """A fixed-seed layout family; this is not an organizer-provided hidden map."""
    seed = _layout_seed(layout_id, split)
    layout_id = int(layout_id)
    rng = np.random.default_rng(seed)
    root = _base_scene(resource_root)
    world = root.find('worldbody')
    # Alternating gaps change topology and require detours from start to goal.
    for i, x in enumerate((2.5, 5., 7.5)):
        gap_y = float(rng.uniform(-1.4, 1.4))
        gap_half = .8
        for side, (lo, hi) in enumerate(((-4., gap_y-gap_half), (gap_y+gap_half, 4.))):
            ET.SubElement(world, 'geom', name=f'wall_{i}_{side}', type='box',
                          pos=f'{x} {(lo+hi)/2} .6', size=f'.12 {(hi-lo)/2} .6', rgba='.5 .5 .5 1')
    for axis, pos, size in [('bottom', '5 -4.1 .6', '6 .1 .6'), ('top', '5 4.1 .6', '6 .1 .6'),
                            ('left', '-1.1 0 .6', '.1 4.2 .6'), ('right', '11.1 0 .6', '.1 4.2 .6')]:
        ET.SubElement(world, 'geom', name='boundary_'+axis, type='box', pos=pos, size=size)
    # Official piles remain actual meshes and vary independently from the walls.
    assets = []
    for i, x in enumerate((3.7, 6.2, 8.7)):
        kind = f'pile_{1+(int(layout_id)+i)%5:02d}'
        path = Path(resource_root)/'obstacles'/kind/'model.xml'
        vertices = _obstacle_vertices(path)
        yaw = float(rng.uniform(-math.pi, math.pi))
        rot = np.array([[math.cos(yaw), -math.sin(yaw), 0.], [math.sin(yaw), math.cos(yaw), 0.], [0., 0., 1.]])
        v = vertices@rot.T
        center = (v.min(0)+v.max(0))/2
        pos = [x-center[0], float(rng.choice([-2.7, 2.7]))-center[1], -v[:, 2].min()]
        _merge_obstacle(root, path, pos, yaw, namespace=f'layout_{i}_')
        assets.append({'asset': kind, 'pos': pos, 'yaw': yaw})
    goal_world = np.array([10., float(rng.uniform(-1., 1.))])
    start_yaw = float(rng.uniform(-math.pi, math.pi))
    co, si = math.cos(start_yaw), math.sin(start_yaw)
    goal = (np.array([[co, si], [-si, co]]) @ goal_world).tolist()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root)
    ET.ElementTree(root).write(output, encoding='utf-8', xml_declaration=True)
    metadata = {'kind': 'variable_layout', 'layout_id': int(layout_id), 'split': split,
                'seed': seed, 'goal': goal, 'goal_frame': 'start', 'goal_world_reference': goal_world.tolist(),
                'start': [0., 0., .4, start_yaw], 'assets': assets,
                'claim': 'local_variant_with_official_meshes_not_hidden_competition_map'}
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    return metadata
