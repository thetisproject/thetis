"""
Analytic wave fields for the tidal inlet
========================================

Stationary, monochromatic waves that enter at the open (north) boundary and propagate south

- wave number k from the dispersion relation omega^2 = g k tanh(kh) (Newton iterations);
- shoaling and refraction (Snell's law): the energy flux E c_g cos(theta) is conserved along the cross-shore
  coordinate, minus the bottom friction dissipation Gamma (omega/(g sinh kh))^2 E with the JONSWAP coefficient
  Gamma (Hasselmann et al., 1973; the default of WAVEWATCH III, switch BT1);
- depth-limited breaking, Hs <= gamma h;
- near-bed orbital velocity amplitude u_b = pi Hs/(T sinh kh), the amplitude of the significant wave. It is
  sqrt(2) times the rms orbital velocity of a spectral model, as SedimentModelOptions.wave_orbital_velocity expects;
- radiation stress S = E (n e e^T + (n - 1/2) I) (Longuet-Higgins and Stewart, 1964), with E = rho g Hs^2/16
  (= rho g H_rms^2/8), n = c_g/c and e the unit vector of propagation.

Behind the barrier the energy that passes the inlet spreads into the lagoon as a beam whose edges are smoothed
over sigma = sqrt(L^2 + (d tan(sigma_theta))^2), at distance d behind the barrier: about one wavelength L near the
inlet (where diffraction acts) and the directional spreading sigma_theta of a short-crested sea further in.
The beam carries the energy flux through the inlet; diffraction and reflection are not resolved.

:func:`generate_wave_fields` computes the fields once, from the still-water depth. :class:`TidalWaveFields`
re-evaluates them every time step at the total depth H = h + eta, so that shoaling, refraction, breaking, the
orbital velocity and the radiation stress follow the tide (and the bed): the local factors are UFL expressions, with
the explicit wave number of Guo (2002); the nonlocal ones (friction along the path, the lagoon beam) are taken from
the still-water solution. Wave-current interaction is not included.
"""
from thetis import *
import numpy
from scipy.special import erf


def wave_number(depth, period, g=9.81):
    """
    Wave number [m-1] of linear waves of period `period` [s] in water of depth `depth` [m]

    Newton iterations on omega^2 = g k tanh(kh), from the explicit approximation of Eckart (1952).
    """
    omega2 = (2*numpy.pi/period)**2
    k = omega2/g/numpy.sqrt(numpy.tanh(omega2*depth/g))
    for i in range(20):
        t = numpy.tanh(k*depth)
        k = k - (g*k*t - omega2)/(g*t + g*k*depth*(1 - t**2))
    return k


def explicit_wave_number(depth, period, g=9.81, exp=numpy.exp):
    """
    Wave number [m-1] from the explicit approximation of Guo (2002), https://doi.org/10.1016/S0029-8018(02)00025-2

    kh = x^2 (1 - exp(-x^beta))^(-1/beta), x = omega sqrt(h/g), beta = 2.4908: within 0.76 % of the root of
    omega^2 = g k tanh(kh) at all depths. Works on arrays and, with the UFL `exp`, on UFL expressions.
    """
    beta = 2.4908
    x2 = (2*numpy.pi/period)**2*depth/g
    return x2*(1 - exp(-x2**(beta/2)))**(-1/beta)/depth


def group_velocity_ratio(k, depth, sinh=numpy.sinh):
    """Ratio n = c_g/c = 1/2 + kh/sinh(2kh) of linear waves"""
    return 0.5 + k*depth/sinh(2*k*depth)


def wave_parameters(x, y, depth, hs=1.5, period=9.6, direction=0.0, gamma=0.73, friction=0.067,
                    spreading=15.0, barrier=(6600.0, 6800.0), inlet=(6500.0, 8500.0), rho=1000.0, g=9.81):
    """
    Significant wave height [m], orbital velocity amplitude [m s-1] and radiation stress [N m-1] at points (x, y)

    :arg x, y, depth: coordinates [m] and still-water depth [m] of all mesh vertices; the depth must depend on y only
    :kwarg hs: significant wave height at the open boundary y = max(y) [m]
    :kwarg period: wave period [s]
    :kwarg direction: direction the waves come from at the open boundary, clockwise from north (y) [deg]
    :kwarg gamma: breaker index, Hs <= gamma h
    :kwarg friction: JONSWAP bottom friction coefficient Gamma [m2 s-3]
    :kwarg spreading: directional spreading of the waves that enter the lagoon [deg]
    :kwarg barrier: y range of the barrier [m]; the lagoon is at y <= barrier[0]
    :kwarg inlet: x range of the inlet opening [m]
    :returns: dict of arrays 'hs', 'ub', 's' (shape (n, 2, 2)) at the points
    """
    depth = numpy.maximum(depth, 0.1)
    # cross-shore depth profile
    y_p, index = numpy.unique(y, return_inverse=True)
    h_p = numpy.zeros_like(y_p)
    h_p[index] = depth
    if numpy.abs(h_p[index] - depth).max() > 1e-6*depth.max():
        raise ValueError('the depth contours must be parallel to the x axis')
    omega = 2*numpy.pi/period
    k = wave_number(h_p, period, g)
    n = 0.5 + k*h_p/numpy.sinh(2*k*h_p)
    cg = n*omega/k
    sin_theta = numpy.sin(numpy.radians(direction))*k[-1]/k
    cos_theta = numpy.sqrt(1 - sin_theta**2)
    decay = friction*(omega/(g*numpy.sinh(k*h_p)))**2/(cg*cos_theta)
    # march the energy flux from the open boundary
    energy_p = numpy.zeros_like(h_p)
    flux = rho*g*hs**2/16*cg[-1]*cos_theta[-1]
    for i in reversed(range(len(y_p))):
        if i < len(y_p) - 1:
            flux *= numpy.exp(-0.5*(decay[i] + decay[i + 1])*(y_p[i + 1] - y_p[i]))
        energy_p[i] = min(flux/(cg[i]*cos_theta[i]), rho*g*(gamma*h_p[i])**2/16)
        flux = energy_p[i]*cg[i]*cos_theta[i]

    energy, k, n = energy_p[index], k[index], n[index]
    sin_theta, cos_theta = sin_theta[index], cos_theta[index]
    # lagoon: beam through the inlet, its edges smoothed by diffraction and directional spreading
    d = numpy.maximum(barrier[0] - y, 0.0)
    shift = -d*sin_theta/cos_theta
    sigma = numpy.sqrt((2*numpy.pi/k)**2 + (d*numpy.tan(numpy.radians(spreading)))**2)
    beam = 0.5*(erf((x - inlet[0] - shift)/(numpy.sqrt(2)*sigma)) - erf((x - inlet[1] - shift)/(numpy.sqrt(2)*sigma)))
    energy = numpy.where(y <= barrier[0], beam*energy, energy)

    wave_height = numpy.sqrt(16*energy/(rho*g))
    e = numpy.stack((-sin_theta, -cos_theta), axis=1)
    s = energy[:, None, None]*(n[:, None, None]*e[:, :, None]*e[:, None, :]
                               + (n - 0.5)[:, None, None]*numpy.eye(2))
    return {'hs': wave_height, 'ub': numpy.pi*wave_height/(period*numpy.sinh(k*depth)), 's': s}


def _wave_parameters_on_mesh(mesh2d, bathymetry_2d, **kwargs):
    """:func:`wave_parameters` at the vertices of this rank (the cross-shore march needs all of them)"""
    xy = Function(VectorFunctionSpace(mesh2d, 'CG', 1)).interpolate(SpatialCoordinate(mesh2d)).dat.data_ro
    depth = bathymetry_2d.dat.data_ro
    # the cross-shore profile needs the depth at all vertices
    comm = mesh2d.comm
    y_all = numpy.concatenate(comm.allgather(xy[:, 1]))
    depth_all = numpy.concatenate(comm.allgather(depth))
    n_local = numpy.concatenate(comm.allgather([len(depth)]))
    start = n_local[:comm.rank].sum()
    x_all = numpy.concatenate(comm.allgather(xy[:, 0]))
    kwargs.setdefault('rho', float(physical_constants['rho0']))
    kwargs.setdefault('g', float(physical_constants['g_grav']))
    waves = wave_parameters(x_all, y_all, depth_all, **kwargs)
    local = slice(start, start + len(depth))
    waves = {key: value[local] for key, value in waves.items()}
    # still-water depth at the open boundary
    waves['boundary_depth'] = depth_all[y_all == y_all.max()].mean()
    return waves


def generate_wave_fields(mesh2d, bathymetry_2d, **kwargs):
    """
    Wave forcing of the tidal inlet from linear wave theory, see :func:`wave_parameters` for the keyword arguments

    :arg mesh2d: the mesh
    :arg bathymetry_2d: still-water depth, a P1 :class:`Function` that depends on y only
    :returns: the near-bed orbital velocity amplitude [m s-1] (P1) and the radiation stress tensor [N m-1] (P1),
        for :attr:`.SedimentModelOptions.wave_orbital_velocity` and :attr:`.ModelOptions2d.wave_radiation_stress`
    """
    waves = _wave_parameters_on_mesh(mesh2d, bathymetry_2d, **kwargs)
    orbital_velocity = Function(bathymetry_2d.function_space(), name='wave_orbital_velocity')
    orbital_velocity.dat.data[:] = waves['ub']
    radiation_stress = Function(TensorFunctionSpace(mesh2d, 'CG', 1), name='wave_radiation_stress')
    radiation_stress.dat.data[:] = waves['s']
    return orbital_velocity, radiation_stress


class TidalWaveFields:
    """
    Wave forcing of the tidal inlet that follows the total depth H = h + eta

    The wave height is Hs = Hs_0 ((c_g0 cos(theta_0))/(c_g cos(theta)))^(1/2) F^(1/2), capped at gamma H: local
    shoaling and Snell refraction at the instantaneous depth, with the wave number of :func:`explicit_wave_number`,
    times a factor F that holds the bottom friction losses along the path and the lagoon beam of
    :func:`wave_parameters`. F^(1/2) is computed once, for a uniform elevation at each of `elevation_levels`, and
    interpolated linearly in the local elevation: exact for a uniform elevation (at the levels), approximate where
    the elevation along the path differs from the local one. At eta = 0 the energy is that of
    :func:`generate_wave_fields`. The fields are UFL expressions of the elevation, the bathymetry and the open
    boundary forcing; :meth:`update` evaluates them into Functions that are created once (taped by pyadjoint).

    :arg mesh2d: the mesh
    :arg bathymetry_2d: P1 bathymetry; if it is the solver's bathymetry the waves follow the bed as well
    :kwarg elevation: water elevation, e.g. ``solver_obj.fields.elev_2d`` (projected on P1); None for still water
    :kwarg boundary_elevation: elevation at the open boundary, e.g. the tidal elevation; None for 0
    :kwarg hs: significant wave height at the open boundary [m], a number or a :class:`Constant` or R-space
        :class:`Function` that may change in time
    :kwarg min_depth: smallest total depth used in the wave formulae [m]
    :kwarg elevation_levels: equally spaced elevations [m] at which F is computed; the elevation is clipped to
        their range
    The other keyword arguments are those of :func:`wave_parameters`.
    """
    def __init__(self, mesh2d, bathymetry_2d, elevation=None, boundary_elevation=None, hs=1.5, min_depth=0.1,
                 elevation_levels=numpy.linspace(-2.0, 2.0, 17), **kwargs):
        kwargs.setdefault('rho', float(physical_constants['rho0']))
        kwargs.setdefault('g', float(physical_constants['g_grav']))
        rho, g = kwargs['rho'], kwargs['g']
        period = kwargs.get('period', 9.6)
        gamma = kwargs.get('gamma', 0.73)
        sin_theta0 = numpy.sin(numpy.radians(kwargs.get('direction', 0.0)))
        omega = 2*numpy.pi/period
        P1_2d = bathymetry_2d.function_space()

        hs_ref = float(hs) if isinstance(hs, (int, float)) else float(hs.dat.data_ro[0])
        if elevation is None:
            elevation_levels = [0.0]

        def local_factor(depth, k0):
            k = explicit_wave_number(depth, period, g)
            cos_theta = numpy.sqrt(1 - (sin_theta0*k0/k)**2)
            return group_velocity_ratio(k, depth)*omega/k*cos_theta

        # F^(1/2) at uniform elevation levels: march wave height / local shoaling and refraction
        bathymetry = Function(P1_2d)
        factors = []
        for eta in elevation_levels:
            bathymetry.dat.data[:] = bathymetry_2d.dat.data_ro + eta
            waves = _wave_parameters_on_mesh(mesh2d, bathymetry, hs=hs_ref, **kwargs)
            h0 = waves['boundary_depth']
            k0 = explicit_wave_number(h0, period, g)
            depth = numpy.maximum(bathymetry.dat.data_ro, min_depth)
            factor = Function(P1_2d, name='wave_nonlocal_factor')
            factor.dat.data[:] = waves['hs']/hs_ref*numpy.sqrt(local_factor(depth, k0)/local_factor(h0, k0))
            factors.append(factor)
        h0 = h0 - elevation_levels[-1]

        # local factors at the total depth
        if elevation is not None:
            self.elevation = Function(P1_2d, name='wave_elevation')
            u, v = TrialFunction(P1_2d), TestFunction(P1_2d)
            problem = LinearVariationalProblem(u*v*dx, elevation*v*dx, self.elevation)
            self.projector = LinearVariationalSolver(
                problem, solver_parameters={'ksp_type': 'cg', 'pc_type': 'jacobi', 'ksp_rtol': 1e-10})
            total_depth = max_value(bathymetry_2d + self.elevation, Constant(min_depth))
        else:
            self.projector = None
            total_depth = max_value(bathymetry_2d, Constant(min_depth))
        boundary_depth = Constant(h0) if boundary_elevation is None else Constant(h0) + boundary_elevation
        k = explicit_wave_number(total_depth, period, g, exp=exp)
        k0 = explicit_wave_number(boundary_depth, period, g, exp=exp)
        n = group_velocity_ratio(k, total_depth, sinh=sinh)
        n0 = group_velocity_ratio(k0, boundary_depth, sinh=sinh)
        sin_theta = sin_theta0*k0/k
        cos_theta = sqrt(1 - sin_theta**2)
        cos_theta0 = numpy.sqrt(1 - sin_theta0**2)
        if len(factors) == 1:
            nonlocal_factor = factors[0]
        else:
            eta = min_value(max_value(self.elevation, elevation_levels[0]), elevation_levels[-1])
            delta = elevation_levels[1] - elevation_levels[0]
            nonlocal_factor = sum(f*max_value(1 - abs(eta - level)/delta, 0)
                                  for f, level in zip(factors, elevation_levels))
        # no square root of F, which is 0 outside the lagoon beam: Hs stays differentiable
        wave_height = min_value(hs*sqrt((n0/k0*cos_theta0)/(n/k*cos_theta))*nonlocal_factor, gamma*total_depth)
        energy = rho*g*wave_height**2/16
        e = as_vector((-sin_theta, -cos_theta))
        self.expressions = {
            'hs': wave_height,
            'ub': numpy.pi*wave_height/(period*sinh(k*total_depth)),
            's': energy*(n*outer(e, e) + (n - 0.5)*Identity(2)),
        }
        self.wave_height = Function(P1_2d, name='wave_height')
        self.orbital_velocity = Function(P1_2d, name='wave_orbital_velocity')
        self.radiation_stress = Function(TensorFunctionSpace(mesh2d, 'CG', 1), name='wave_radiation_stress')
        self.update()

    def update(self):
        """Evaluate the wave fields at the current elevation, bathymetry and boundary forcing"""
        if self.projector is not None:
            self.projector.solve()
        self.wave_height.interpolate(self.expressions['hs'])
        self.orbital_velocity.interpolate(self.expressions['ub'])
        self.radiation_stress.interpolate(self.expressions['s'])
