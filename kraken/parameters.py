"""Physical inputs and the scales that convert them to Kraken model units."""

from dolfinx import fem, default_scalar_type
import numpy as np
import ufl
secperyr = 31556926




class Params:
    """Material constants and derived scales for one DOLFINx mesh.

    Set `sim.params.H.value` and `sim.params.l.value` in metres, `dt.value`
    in seconds, `E.value` and `σt.value` in Pa and `Kic.value` in Pa √m.
    Set the temperature `T` in degrees Celsius and the Glen factor `A0` in
    Pa⁻ⁿ s⁻¹ separately. Changing temperature leaves the rate factor unchanged.

    The scalar inputs are DOLFINx constants. Set the reference density and
    water level through the properties `ρc` and `sea_level` before building
    forms. Properties ending in `_float` evaluate scalar values in Python.
    Use the symbolic scales in UFL expressions.
    """
    def __init__(self,msh):

        self.msh = msh

        # Default material properties
        self.T = fem.Constant(msh,default_scalar_type(-20.0)) # Temperature in Celsius
        self.ρi = fem.Constant(msh,default_scalar_type(900)) # Density of ice
        self.ρw = fem.Constant(msh,default_scalar_type(1000)) # Density of water in ocean
        self.ρm = fem.Constant(msh,default_scalar_type(1000)) # Density of melt water in crack
        self.g = fem.Constant(msh,default_scalar_type(9.81)) # Gravitational acceleration
        self.E = fem.Constant(msh,default_scalar_type(9.33e9)) # Young's modulus
        self.ν = fem.Constant(msh,default_scalar_type(0.325)) # Poisson's ratio
        self.A0 = fem.Constant(msh,default_scalar_type(1.2e-25)) # Flow law parameter
        self.n = fem.Constant(msh,default_scalar_type(3.0)) # Flow law exponent
        self.H = fem.Constant(msh,default_scalar_type(100)) # Characteristic length
        self.l = fem.Constant(msh,default_scalar_type(0.5)) # Regularisation length
        self.dt = fem.Constant(msh,default_scalar_type(3600*24)) # Timestep in seconds
        self.patm = fem.Constant(msh,default_scalar_type(0.0)) # Atmospheric pressure
        self.ge_tol = fem.Constant(msh,default_scalar_type(1e-12)) # Elastic degradation tolerance
        self.crack_level_above_sea = fem.Constant(msh,default_scalar_type(0.0)) # Water level for hydrostatic pressure
        self.viscosity_tol = fem.Constant(msh,default_scalar_type(0.1)) # Viscosity regularisation
        self.β = fem.Constant(msh,default_scalar_type(0.0)) # Basal friction coefficient
        self.ηcrack = fem.Constant(msh,default_scalar_type(0.0)) # Viscosity added inside fully broken ice

        self.σt = fem.Constant(msh,default_scalar_type(0.2e6)) # Tensile strength
        self.Kic = fem.Constant(msh,default_scalar_type(100e3)) # Fracture toughness

        self._sea_level_override = None
        self._ρc_override = None

    @property
    def sea_level(self):
        """Water surface elevation in metres from the base, defaulting to flotation."""
        if self._sea_level_override is None:
            return self.ρi / self.ρw * self.H
        else:
            return self._sea_level_override

    @sea_level.setter
    def sea_level(self, value):
        self._sea_level_override = fem.Constant(self.msh,default_scalar_type(value))

    @property
    def ψcrit(self):
        """Dimensional AT2 threshold σt²/(2E) in J m⁻³."""
        return self.σt**2 / (2*self.E)

    @property
    def Gc(self):
        """Fracture energy Kic²(1 − ν²)/E in J m⁻²."""
        return self.Kic**2*(1-self.ν**2)/self.E


    @property
    def uc(self):
        """Displacement scale in metres, equal to H times the strain scale."""
        return self.ρc * self.g * self.H**2 / self.μ

    @property
    def ucstar(self):
        """Strain scale pc/μ, also the displacement scale divided by H."""
        return self.uc/self.H
    
    @property
    def ucstar_float(self):
        """Evaluate the scalar strain scale pc/μ for numerical boundary data."""
        μ = self.E.value / (2 * (1 + self.ν.value))
        return self.ρc.value * self.g.value * self.H.value / μ
    
    @property
    def crack_level_star(self):
        '''Non dimensional crack water level'''
        return self.crack_level_above_sea / self.H + self.sea_level_star
    
    @property
    def sea_level_star(self):
        '''Non dimensional sea-level'''
        return self.sea_level / self.H
    
    @property
    def τ(self):
        """Material time scale 1/(A0 μ pcⁿ⁻¹) in seconds."""
        return self.A0**(-1) * self.ucstar**(1-self.n) * self.μ**(-self.n)

    @property
    def τ_float(self):
        """Evaluate the material time scale in seconds for the time integrator."""
        A0 = self.A0.value
        ucstar = self.ucstar_float
        μ = self.E.value / (2 * (1 + self.ν.value))
        n = self.n.value
        return A0**(-1) * ucstar**(1-n) * μ**(-n)
    
    @property
    def ηc(self):
        """Viscosity scale μτ in Pa s."""
        return self.τ*self.μ

    @property
    def ηcrackstar(self):
        """Crack viscosity divided by its scale."""
        return self.ηcrack/self.ηc
    

    @property
    def dtstar(self):
        """Dimensionless timestep dt/τ."""
        return self.dt / self.τ
    
    @property
    def Hc(self):
        """Energy density scale pc²/μ in J m⁻³."""
        return self.μ*(self.ucstar)**2
    
    @property
    def ψcritstar(self):
        '''Non-dimensional energy threshold'''
        return self.ψcrit / self.Hc

    @property
    def C_inertia(self):
        """Coefficient of acceleration in the scaled momentum equation."""
        return self.ρc * self.H**2 / (self.μ * self.τ**2)
    
    @property
    def pc(self):
        """Stress scale ρc g H in Pa."""
        return self.μ * self.ucstar
    
    @property
    def ρc(self):
        """Density scale in kg m⁻³. Defaults to the ice density."""
        if self._ρc_override == None:
            return self.ρi
        else:
            return self._ρc_override

    @ρc.setter
    def ρc(self, value):
        self._ρc_override = fem.Constant(self.msh,default_scalar_type(value))
    
    @property
    def pwc(self):
        """Pressure scale in Pa, equal to the stress scale."""
        return self.ρc * self.g * self.H
    
    @property
    def ρistar(self):
        '''Non-dimensional ice density'''
        return self.ρi/self.ρc
    
    @property
    def ρwstar(self):
        '''Non-dimensional water density'''
        return self.ρw/self.ρc

    @property
    def ρmstar(self):
        """Meltwater density relative to the reference density."""
        return self.ρm/self.ρc
    
    @property
    def δ(self):
        """Relative density contrast 1 − ρi/ρw."""
        return 1-self.ρi/self.ρw
    
    
    @property
    def patmstar(self):
        '''Non-dimensional atmospheric pressure'''
        return self.patm / self.pwc



    @property
    def lstar(self):
        """Regularisation length relative to thickness, ℓ/H."""
        return self.l/self.H


    @property
    def λ(self):
        """First Lamé parameter."""
        return self.ν * self.E / ((1 + self.ν) * (1 - 2 * self.ν))

    @property
    def μ(self):
        """Second Lamé parameter"""
        return self.E / (2 * (1 + self.ν))



    @property
    def C3(self):
        """Dimensionless energy ratio μ uc²/(Gc H)."""
        return self.μ * self.uc**2 / (self.Gc * self.H)
    


    @property
    def βc(self):
        """Basal drag scale pc τ/uc."""
        return self.pc*self.τ/self.uc

    @property
    def βstar(self):
        """Linear basal drag coefficient divided by its scale."""
        return self.β/self.βc

    


