"""Build decoder and propagation parameters only from admitted device records."""
from ..data.device_catalog import candidate_combinations, resolve_combo
from ..simulator.laser_s_torch import LaserSPhysics
from .hybrid import DeviceLengthDecoder


def prepare_devices(catalog, common):
    required = {'reference_wavelength_nm', 'lumped_loss_db', 'ase_nsp',
                'initial_energy_pJ', 'fixed_delay_s'}
    if set(common) != required:
        raise ValueError('explicit common wavelength, loss, noise, seed-energy and fixed delay required')
    classes = candidate_combinations(catalog, ready_only=True)
    if not classes:
        raise ValueError('no admitted device combinations; complete catalog physics before simulation')
    bounds, physics = [], []
    for combo in classes:
        records = resolve_combo(catalog, combo)
        value = lambda kind, key: records[kind][key]['value']
        accounting = value('coupler', 'pigtail_accounting')
        # fixed_delay_s covers OTHER fixed components; coupler tails are counted here once.
        tail_delay = accounting.get('delay_ps', 0.)*1e-12
        pair = lambda key: (value('edf', key), value('smf', key))
        p = LaserSPhysics(
            **{key: v for key, v in common.items() if key != 'fixed_delay_s'},
            fixed_delay_s=common['fixed_delay_s']+tail_delay,
            gain_center_nm=value('edf', 'gain_center_nm'),
            gain_wavelength_bounds_nm=tuple(value('edf', 'gain_wavelength_bounds_nm')),
            beta2_ps2_m=pair('beta2_ps2_m'), beta3_ps3_m=pair('beta3_ps3_m'),
            gamma_W_inv_m_inv=pair('gamma_W_inv_m_inv'),
            attenuation_db_m=pair('attenuation_db_m'), group_indices=pair('group_index'),
            output_fraction=value('coupler', 'output_fraction'),
            coupler_excess_loss_db=value('coupler', 'excess_loss_db'),
            sa_depth=value('cnt', 'depth'), sa_nonsaturable_loss=value('cnt', 'nonsaturable_loss'),
            sa_saturation_power_W=value('cnt', 'saturation_power_W'),
            gain_db_m=value('edf', 'gain_db_m'),
            gain_saturation_energy_pJ=value('edf', 'gain_saturation_energy_pJ'))
        physics.append(p)
        bounds.append(value('edf', 'design_length_bounds_m'))
    decoder = DeviceLengthDecoder(bounds, [p.group_indices for p in physics],
                                  [p.fixed_delay_s for p in physics])
    return classes, decoder, physics
