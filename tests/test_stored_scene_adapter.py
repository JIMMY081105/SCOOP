"""Check saved via-object semantics and exact imported physical defaults."""
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from scoop.scene.mesh_import import append_world, world_name
from scoop.scene.stored import StoredQuery


def test_via_object_is_the_keepout_and_saved_parameters_are_used() -> None:
    data = dict(nodes=[dict(id=i, bbox=dict(min=[i, 0, 0], max=[i+.1, .1, .2])) for i in (1, 2, 3)],
                constraints=dict(params=dict(unsafe_spatial=dict(keep_out_margin_m=.17, keep_out_height_m=.4, keep_out_near_m=.22)),
                                 edges=[dict(id='saved', kind='unsafe_spatial', **{'from':1, 'to':2},
                                             values=dict(relation='above', via=[3]), reasons=['saved reason'], uncertain=True)]))
    legacy = SimpleNamespace(cons=lambda d, kind, frm: d['constraints']['edges'])
    query = StoredQuery(legacy)
    result = query.keepout(data, data['nodes'][0])['regions'][0]
    assert result['other'] == 3 and result['stored_route_target'] == 2
    assert result['min_m'] == [2.83, -.17, .2]
    assert result['max_m'] == [3.27, .27, .6]
    data['constraints']['edges'][0]['values']['via'] = [99]
    with pytest.raises(ValueError, match='missing via'):
        query.keepout(data, data['nodes'][0])


def test_import_preserves_world_defaults_mass_and_normalizes_only_names(tmp_path: Path) -> None:
    source = tmp_path/'source'
    source.mkdir()
    text = '''<mujoco><compiler angle="radian"/><default><geom friction="0.6 0.02 0.001" condim="4" solref="0.03 1"/></default><asset/><worldbody><geom name="table" type="box" size="1 1 .1"/><body name="obj_09_cleaned" pos="0 0 1"><freejoint name="obj_09_cleaned_free"/><geom name="obj_09_cleaned_g" type="box" size=".1 .2 .3" mass=".7"/></body></worldbody></mujoco>'''
    (source/'scene.xml').write_text(text, 'utf-8')
    robot = ET.fromstring('<mujoco><compiler angle="radian"/><default/><asset/><worldbody/></mujoco>')
    append_world(robot, source, tmp_path)
    combined = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding='unicode'))
    original = mujoco.MjModel.from_xml_path(str(source/'scene.xml'))
    assert world_name('obj_09_cleaned_g') == 'k_obj_9_cleaned_g'
    for name in ('table', 'obj_09_cleaned_g'):
        a, b = original.geom(name).id, combined.geom(world_name(name)).id
        for field in ('geom_friction', 'geom_condim', 'geom_solref', 'geom_solimp', 'geom_pos', 'geom_quat', 'geom_size'):
            assert np.array_equal(getattr(original, field)[a], getattr(combined, field)[b]), field
    assert original.body_mass[original.body('obj_09_cleaned').id] == combined.body_mass[combined.body('k_obj_9_cleaned').id]
