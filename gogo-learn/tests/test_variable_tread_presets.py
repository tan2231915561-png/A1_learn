from gogo_learn.dreamwaq import terrain_presets


def test_stairs_preset_includes_available_variable_siblings():
    available = ('flat', 'pyramid_stairs', 'pyramid_stairs_variable',
                 'pyramid_stairs_inv', 'pyramid_stairs_inv_variable', 'random_rough')
    assert terrain_presets.preset_terrain_types('stairs', available) == (
        'pyramid_stairs', 'pyramid_stairs_variable',
        'pyramid_stairs_inv', 'pyramid_stairs_inv_variable')


def test_old_tasks_and_unfiltered_mixed_keep_their_choices():
    assert terrain_presets.preset_terrain_types('stairs', ('pyramid_stairs', 'pyramid_stairs_inv')) == (
        'pyramid_stairs', 'pyramid_stairs_inv')
    assert terrain_presets.preset_terrain_types('mixed', ('pyramid_stairs_variable',)) is None
    assert terrain_presets.preset_terrain_types('boxes', ('boxes', 'pyramid_stairs_variable')) == ('boxes',)
