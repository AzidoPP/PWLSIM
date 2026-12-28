"""The package as a module whose settings can be assigned: pwlsim.<NAME> = value of a setting (constants.TUNABLES) reaches the
module constants, a fixed name refuses it, and the names of the optional layers are loaded at their first use."""
from types import ModuleType

from . import constants


class _PublicModule(ModuleType):
    def __getattr__(self, name):
        for exports, load in self._layers.items():
            if name in exports:
                # the import sets the submodule as an attribute, which the function of the same name replaces
                super().__setattr__(name, load()[name])
                return super().__getattribute__(name)
        raise AttributeError('module %r has no attribute %r' % (self.__name__, name))

    def __dir__(self):
        return sorted({*super().__dir__(), *(name for exports in self._layers for name in exports)})

    def __setattr__(self, name, value):
        if name in self._fixed_names:
            raise AttributeError('pwlsim.%s cannot be changed: it is %s.  Settings that take effect at the next solve: '
                                 '%s' % (name, self._fixed_names[name], ', '.join(self._tunable_names)))
        if isinstance(value, ModuleType) and any(name in exports for exports in self._layers):
            value = getattr(value, name)        # the import of a layer named like one of its functions
        super().__setattr__(name, value)
        if name in self._tunable_names:
            setattr(constants, name, value)

    def __delattr__(self, name):
        if name in self._fixed_names or name in self._tunable_names:
            raise AttributeError('pwlsim.%s cannot be deleted' % name)
        super().__delattr__(name)


def install(package, layers, fixed, tunables):
    """layers: {names: function that imports them and returns them by name}"""
    vars(package).update(_layers=layers, _fixed_names=dict(fixed), _tunable_names=tuple(tunables))
    package.__class__ = _PublicModule
