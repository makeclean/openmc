#!/usr/bin/env python3
"""Generate an MGXS library that includes extra ``(n,Xt)`` reaction data.

The built-in PWR pin-cell example model is used as a continuous-energy OpenMC
input.  ``Model.convert_to_multigroup`` generates the standard MGXS library
and, because ``extra_mgxs_types=['(n,Xt)']`` is requested, also writes the
additional reaction cross sections under::

    <material>/<TTT>K/reactions/(n,Xt)

The resulting ``mgxs.h5`` can be read back with ``openmc.MGXSLibrary`` or
directly with h5py.
"""

from pathlib import Path

import h5py

import openmc
import openmc.mgxs


def main():
    output_dir = Path(__file__).resolve().parent
    mgxs_path = output_dir / 'mgxs.h5'

    # Continuous-energy example model supplied with OpenMC.
    model = openmc.examples.pwr_pin_cell()

    # Replace the example's Zircaloy cladding with pure Li-6 at 1.0 g/cm3.
    zircaloy = next(
        material for material in model.materials
        if material.name == 'Zircaloy'
    )
    li6_clad = openmc.Material(name='Li6 clad')
    li6_clad.set_density('g/cm3', 1.0)
    li6_clad.add_nuclide('Li6', 1.0)
    for cell in model.geometry.get_all_cells().values():
        if cell.fill is zircaloy:
            cell.fill = li6_clad
    model.materials = openmc.Materials([
        li6_clad if material is zircaloy else material
        for material in model.materials
    ])

    # Two-group structure: thermal and fast.
    groups = openmc.mgxs.EnergyGroups([1.0e-5, 0.625, 20.0e6])

    # Generate mgxs.h5 in the normal way, requesting the extra (n,Xt)
    # reaction cross section.  The keyword arguments for particles/batches
    # are only here to keep this example quick; remove them for production
    # data (the method defaults are 2000 particles and 200 batches, with 100
    # inactive batches).
    model.convert_to_multigroup(
        method='material_wise',
        groups=groups,
        mgxs_path=mgxs_path,
        overwrite_mgxs_library=True,
        extra_mgxs_types=['(n,Xt)'],
        particles=2000,
        batches=110,
    )

    print(f'\nWrote {mgxs_path}')

    # Inspect the raw HDF5 layout.  Each material gets an optional
    # "reactions" subgroup containing datasets named after the extra MGXS
    # reaction type(s).
    print('\nRaw HDF5 datasets:')
    with h5py.File(mgxs_path, 'r') as h5:
        for name, group in h5.items():
            if not isinstance(group, h5py.Group):
                continue
            for temperature_group in group:
                if not temperature_group.endswith('K'):
                    continue
                try:
                    reaction_data = (
                        group[temperature_group]['reactions']['(n,Xt)'][()]
                    )
                except KeyError:
                    continue
                print(
                    f'  {name}/{temperature_group}/reactions/(n,Xt) = '
                    f'{reaction_data}'
                )

    # Read the file through OpenMC's Python API as well.
    print('\nValues read through openmc.MGXSLibrary:')
    library = openmc.MGXSLibrary.from_hdf5(mgxs_path)
    for xsdata in library.xsdatas:
        if '(n,Xt)' not in xsdata.reactions:
            continue
        for i, temperature in enumerate(xsdata.temperatures):
            print(
                f"  {xsdata.name} at {temperature:g} K: "
                f"{xsdata.reactions['(n,Xt)'][i]}"
            )


if __name__ == '__main__':
    main()
