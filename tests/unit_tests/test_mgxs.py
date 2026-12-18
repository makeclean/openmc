import copy

import h5py
import numpy as np
import pytest

import openmc


@pytest.fixture(params=[
    'scatter matrix', 'consistent scatter matrix',
    'scatter probability matrix',
])
def scattering_matrix(request):
    groups = openmc.mgxs.EnergyGroups([1.0, 10.0, 100.0, 1000.0])
    mgxs = openmc.mgxs.MGXS.get_mgxs(
        request.param, openmc.Material(), 'material', groups)
    if request.param.startswith('consistent'):
        mgxs.correction = None
    for tally in mgxs.tallies.values():
        tally._derived = True
        tally._mean = np.ones(tally.shape)
        tally._std_dev = np.zeros(tally.shape)
    return mgxs


def test_matrix_slice_requires_full_groups(scattering_matrix):
    mgxs = scattering_matrix
    with pytest.raises(ValueError, match=r'Use get_xs\(\)'):
        mgxs.get_slice(out_groups=[1])
    assert np.allclose(
        mgxs.get_slice(in_groups=[3, 2, 1], out_groups=[3, 2, 1]).get_xs(),
        mgxs.get_xs())


@pytest.mark.parametrize('scattering_matrix', [
    'consistent scatter matrix', 'scatter probability matrix',
], indirect=True)
def test_matrix_slice_retains_normalization(scattering_matrix):
    full = scattering_matrix.get_xs()
    sliced = scattering_matrix.get_slice(in_groups=[1, 2])
    assert np.allclose(sliced.get_xs(), full[:2, :])
    assert np.allclose(
        sliced.get_slice(in_groups=[1], out_groups=[1, 2, 3]).get_xs(),
        full[:1, :])


@pytest.mark.parametrize('scattering_matrix', ['scatter matrix'],
                         indirect=True)
def test_matrix_slice_to_p0(scattering_matrix):
    mgxs = scattering_matrix
    mgxs.correction = None
    mgxs.legendre_order = 1
    with pytest.warns(UserWarning, match='ignored'):
        mgxs.correction = 'P0'
    with pytest.raises(ValueError, match=r'Use get_xs\(\)'):
        mgxs.get_slice(in_groups=[1], legendre_order=0)


def test_condensation_with_shared_energy_filter():
    groups = openmc.mgxs.EnergyGroups([1.0, 10.0, 100.0, 1000.0])
    total = openmc.mgxs.TotalXS(openmc.Material(), 'material', groups)
    flux = total.tallies['flux']
    reaction = total.tallies['total']
    energy = flux.find_filter(openmc.EnergyFilter)
    assert reaction.find_filter(openmc.EnergyFilter) is energy

    for tally, mean, std_dev in (
            (flux, [1.0, 2.0, 3.0], [0.1, 0.2, 0.3]),
            (reaction, [2.0, 8.0, 18.0], [0.2, 0.4, 0.6])):
        tally._derived = True
        tally._mean = np.array(mean).reshape(tally.shape)
        tally._std_dev = np.array(std_dev).reshape(tally.shape)

    coarse_groups = openmc.mgxs.EnergyGroups([1.0, 100.0, 1000.0])
    condensed = total.get_condensed_xs(coarse_groups)
    assert np.allclose(condensed.get_xs(), [6.0, 10.0 / 3.0])
    assert np.array_equal(
        condensed.tallies['flux'].mean.ravel(), [3.0, 3.0])
    assert np.allclose(
        condensed.tallies['total'].std_dev.ravel(),
        [np.hypot(0.2, 0.4), 0.6])
    for tally in condensed.tallies.values():
        assert np.array_equal(
            tally.find_filter(openmc.EnergyFilter).values,
            coarse_groups.group_edges)

    assert reaction.find_filter(openmc.EnergyFilter) is energy
    assert np.array_equal(energy.values, groups.group_edges)
    assert np.array_equal(total.get_xs(), [6.0, 4.0, 2.0])
    assert np.array_equal(flux.mean.ravel(), [1.0, 2.0, 3.0])

    # A second condensation must still use the original fine-group data.
    single_group = openmc.mgxs.EnergyGroups([1.0, 1000.0])
    assert np.allclose(total.get_condensed_xs(single_group).get_xs(), 28.0 / 6.0)


def _filled_xsdata(name='mat', temperatures=(294.0,),
                   representation='isotropic'):
    groups = openmc.mgxs.EnergyGroups([0.0, 1.0, 20.0e6])
    xsdata = openmc.XSdata(
        name, groups, temperatures=list(temperatures),
        representation=representation)
    xsdata.order = 0
    if representation == 'angle':
        xsdata.num_polar = 2
        xsdata.num_azimuthal = 3
        vector_shape = (2, 3, 2)
        scatter_shape = (2, 3, 2, 2, 1)
    else:
        vector_shape = (2,)
        scatter_shape = (2, 2, 1)

    for i, temp in enumerate(temperatures):
        xsdata.set_total(np.full(vector_shape, i + 1.0), temp)
        xsdata.set_absorption(np.full(vector_shape, 0.2 * (i + 1)), temp)
        scatter = np.zeros(scatter_shape)
        if representation == 'angle':
            scatter[:, :, 0, 0, 0] = 1.0
        else:
            scatter[0, 0, 0] = 1.0
        xsdata.set_scatter_matrix(scatter, temp)
    return xsdata, groups


def _populate_derived_tallies(mgxs_lib):
    for mgxs_by_type in mgxs_lib.all_mgxs.values():
        for mgxs in mgxs_by_type.values():
            for tally in mgxs.tallies.values():
                tally._derived = True
                tally._mean = np.ones(tally.shape)
                tally._std_dev = np.zeros(tally.shape)


def test_xsdata_reaction_validation():
    xsdata, _ = _filled_xsdata()
    vector = np.array([1.0, 2.0])
    matrix = np.array([[3.0, 4.0], [5.0, 6.0]])

    xsdata.set_reaction('(n,Xt)', vector)
    xsdata.set_reaction('(n,2n) matrix', matrix)
    assert set(xsdata.reactions) == {'(n,Xt)', '(n,2n) matrix'}
    np.testing.assert_allclose(xsdata.reactions['(n,Xt)'][0], vector)
    np.testing.assert_allclose(xsdata.reactions['(n,2n) matrix'][0], matrix)

    with pytest.raises(ValueError, match='reaction shape'):
        xsdata.set_reaction('(n,Xt)', matrix)
    with pytest.raises(ValueError, match='reaction shape'):
        xsdata.set_reaction('(n,2n) matrix', vector)
    with pytest.raises(TypeError):
        xsdata.set_reaction(1, vector)
    with pytest.raises(ValueError, match='non-empty'):
        xsdata.set_reaction('', vector)
    with pytest.raises(ValueError, match='cannot contain'):
        xsdata.set_reaction('(n,Xt)/x', vector)
    with pytest.raises(ValueError, match='reserved'):
        xsdata.set_reaction('reactions', vector)
    with pytest.raises(ValueError, match='standard MGXS type'):
        xsdata.set_reaction('total', vector)


def test_xsdata_reaction_angle_shapes():
    xsdata, _ = _filled_xsdata(representation='angle')
    vector = np.arange(12.0).reshape(2, 3, 2)
    matrix = np.arange(24.0).reshape(2, 3, 2, 2)

    xsdata.set_reaction('(n,Xt)', vector)
    xsdata.set_reaction('(n,2n) matrix', matrix)
    np.testing.assert_allclose(xsdata.reactions['(n,Xt)'][0], vector)
    np.testing.assert_allclose(xsdata.reactions['(n,2n) matrix'][0], matrix)

    with pytest.raises(ValueError, match='reaction shape'):
        xsdata.set_reaction('(n,Xt)', np.ones(2))
    with pytest.raises(ValueError, match='reaction shape'):
        xsdata.set_reaction('(n,2n) matrix', np.ones((2, 2)))


def test_xsdata_reaction_temperature_data():
    xsdata, _ = _filled_xsdata(temperatures=[294.0, 600.0])
    xsdata.set_reaction('(n,Xt)', np.array([1.0, 2.0]), 294.0)
    xsdata.set_reaction('(n,Xt)', np.array([3.0, 4.0]), 600.0)

    clone = copy.deepcopy(xsdata)
    clone.reactions['(n,Xt)'][0][0] = 99.0
    assert xsdata.reactions['(n,Xt)'][0][0] == 1.0
    np.testing.assert_allclose(
        clone.reactions['(n,Xt)'][1], [3.0, 4.0])

    clone.add_temperature(900.0)
    assert clone.reactions['(n,Xt)'][-1] is None

    low, _ = _filled_xsdata(temperatures=[294.0])
    low.set_reaction('(n,Xt)', np.array([1.0, 2.0]), 294.0)
    high, _ = _filled_xsdata(temperatures=[600.0])
    high.set_reaction('(n,Xt)', np.array([3.0, 4.0]), 600.0)
    high.set_reaction(
        '(n,2n) matrix', np.array([[1.0, 2.0], [3.0, 4.0]]), 600.0)

    combined, _ = _filled_xsdata(temperatures=[294.0])
    combined.add_temperature_data(low)
    combined.add_temperature_data(high)
    assert len(combined.temperatures) == 2
    np.testing.assert_allclose(
        combined.reactions['(n,Xt)'][0], [1.0, 2.0])
    np.testing.assert_allclose(
        combined.reactions['(n,Xt)'][1], [3.0, 4.0])
    assert combined.reactions['(n,2n) matrix'][0] is None
    np.testing.assert_allclose(
        combined.reactions['(n,2n) matrix'][1],
        [[1.0, 2.0], [3.0, 4.0]])


def test_xsdata_reaction_convert_representation():
    xsdata, _ = _filled_xsdata()
    vector = np.array([1.0, 2.0])
    matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
    xsdata.set_reaction('(n,Xt)', vector)
    xsdata.set_reaction('(n,2n) matrix', matrix)

    angle = xsdata.convert_representation('angle', 2, 3)
    assert angle.reactions['(n,Xt)'][0].shape == (2, 3, 2)
    assert angle.reactions['(n,2n) matrix'][0].shape == (2, 3, 2, 2)
    np.testing.assert_allclose(
        angle.reactions['(n,Xt)'][0], np.broadcast_to(vector, (2, 3, 2)))
    np.testing.assert_allclose(
        angle.reactions['(n,2n) matrix'][0],
        np.broadcast_to(matrix, (2, 3, 2, 2)))

    isotropic = angle.convert_representation('isotropic')
    np.testing.assert_allclose(isotropic.reactions['(n,Xt)'][0], vector)
    np.testing.assert_allclose(
        isotropic.reactions['(n,2n) matrix'][0], matrix)


def test_extra_reaction_flux_weighted_reaction_rate_from_hdf5(
        run_in_tmpdir):
    xsdata, groups = _filled_xsdata(name='mat')
    reaction_xs = np.array([0.5, 0.25])
    xsdata.set_reaction('(n,Xt)', reaction_xs)

    library = openmc.MGXSLibrary(groups)
    library.add_xsdata(xsdata)
    library.export_to_hdf5('mgxs.h5')

    loaded = openmc.MGXSLibrary.from_hdf5('mgxs.h5').xsdatas[0]
    loaded_reaction_xs = loaded.reactions['(n,Xt)'][0]
    np.testing.assert_allclose(loaded_reaction_xs, reaction_xs)

    flux = np.array([4.0, 2.0])
    reaction_rate = np.sum(flux * loaded_reaction_xs)
    assert reaction_rate == pytest.approx(4.0 * 0.5 + 2.0 * 0.25)
    assert reaction_rate / np.sum(flux) == pytest.approx(2.5 / 6.0)


def test_xsdata_reaction_hdf5_roundtrip(run_in_tmpdir):
    temperatures = [294.0, 600.0]
    xsdata, groups = _filled_xsdata(temperatures=temperatures)
    reaction_vectors = {
        294.0: np.array([1.0, 2.0]),
        600.0: np.array([3.0, 4.0]),
    }
    reaction_matrices = {
        294.0: np.array([[1.0, 2.0], [3.0, 4.0]]),
        600.0: np.array([[5.0, 6.0], [7.0, 8.0]]),
    }
    for temp in temperatures:
        xsdata.set_reaction('(n,Xt)', reaction_vectors[temp], temp)
        xsdata.set_reaction(
            '(n,2n) matrix', reaction_matrices[temp], temp)

    library = openmc.MGXSLibrary(groups)
    library.add_xsdata(xsdata)
    library.export_to_hdf5('mgxs.h5')

    with h5py.File('mgxs.h5', 'r') as f:
        for temp in temperatures:
            group = f[f'mat/{int(temp)}K/reactions']
            assert set(group.keys()) == {'(n,Xt)', '(n,2n) matrix'}
            np.testing.assert_allclose(
                group['(n,Xt)'][()], reaction_vectors[temp])
            np.testing.assert_allclose(
                group['(n,2n) matrix'][()], reaction_matrices[temp])

    loaded = openmc.MGXSLibrary.from_hdf5('mgxs.h5').xsdatas[0]
    loaded_temps = list(loaded.temperatures)
    for temp in temperatures:
        i = loaded_temps.index(temp)
        np.testing.assert_allclose(
            loaded.reactions['(n,Xt)'][i], reaction_vectors[temp])
        np.testing.assert_allclose(
            loaded.reactions['(n,2n) matrix'][i], reaction_matrices[temp])

    # A library without additional reactions remains readable and has no
    # reactions subgroup.
    legacy, legacy_groups = _filled_xsdata(name='legacy')
    legacy_library = openmc.MGXSLibrary(legacy_groups)
    legacy_library.add_xsdata(legacy)
    legacy_library.export_to_hdf5('legacy.h5')
    with h5py.File('legacy.h5', 'r') as f:
        assert 'reactions' not in f['legacy/294K']
    loaded_legacy = openmc.MGXSLibrary.from_hdf5('legacy.h5').xsdatas[0]
    assert loaded_legacy.reactions == {}

    # Reactions only present at some temperatures are written only there.
    partial, partial_groups = _filled_xsdata(
        name='partial', temperatures=temperatures)
    partial.set_reaction('(n,Xt)', np.array([1.0, 2.0]), 294.0)
    partial_library = openmc.MGXSLibrary(partial_groups)
    partial_library.add_xsdata(partial)
    partial_library.export_to_hdf5('partial.h5')
    with h5py.File('partial.h5', 'r') as f:
        assert 'reactions' in f['partial/294K']
        assert 'reactions' not in f['partial/600K']
    loaded_partial = openmc.MGXSLibrary.from_hdf5('partial.h5').xsdatas[0]
    partial_temps = list(loaded_partial.temperatures)
    partial_i = partial_temps.index(294.0)
    np.testing.assert_allclose(
        loaded_partial.reactions['(n,Xt)'][partial_i], [1.0, 2.0])


def test_mgxs_library_arbitrary_reactions():
    material = openmc.Material(name='mat')
    geometry = openmc.Geometry([openmc.Cell(fill=material)])
    groups = openmc.mgxs.EnergyGroups([0.0, 0.625, 20.0e6])

    library = openmc.mgxs.Library(geometry)
    library.domain_type = 'material'
    library.energy_groups = groups
    library.correction = None
    library.mgxs_types = [
        'total', 'absorption', 'scatter matrix', '(n,Xt)',
        '(n,2n) matrix']
    library.build_library()
    _populate_derived_tallies(library)
    library._sp_filename = 'statepoint.h5'

    domain = library.domains[0]
    xsdata = library.get_xsdata(domain, 'mat')
    assert set(xsdata.reactions) == {'(n,Xt)', '(n,2n) matrix'}
    assert xsdata.reactions['(n,Xt)'][0].shape == (2,)
    assert xsdata.reactions['(n,2n) matrix'][0].shape == (2, 2)

    mgxs_file = library.create_mg_library(xsdata_names=['mat'])
    assert set(mgxs_file.xsdatas[0].reactions) == {
        '(n,Xt)', '(n,2n) matrix'}

    mgxs_file.export_to_hdf5('mgxs.h5')
    with h5py.File('mgxs.h5', 'r') as f:
        reaction_group = f['mat/294K/reactions']
        assert set(reaction_group.keys()) == {
            '(n,Xt)', '(n,2n) matrix'}
        np.testing.assert_allclose(
            reaction_group['(n,Xt)'][()],
            xsdata.reactions['(n,Xt)'][0])
        np.testing.assert_allclose(
            reaction_group['(n,2n) matrix'][()],
            xsdata.reactions['(n,2n) matrix'][0])
