"""Keep writes through the public module visible to the globals of moved functions."""
import sys
from types import ModuleType


def register_bindings(bindings, canonical_names, namespace):
    for name, destinations in bindings.items():
        for key in (name, canonical_names.get(name)):
            if key is not None and key in namespace:
                destinations.append((namespace, key))


class _PublicModule(ModuleType):
    def _load_layer(self, name):
        layer = self._loaders[name]()
        if name in self._deferred:
            self._publish_layer(name, layer)
        return layer

    def _publish_layer(self, name, layer):
        # Import machinery also sets the parent attribute for an explicitly imported submodule.
        public, namespace = super().__dict__, vars(layer)
        exports = self._deferred.get(name)
        if exports is None:
            return
        configure = self._layer_setup.get(name)
        if configure is not None:
            configure(layer)
        for export in exports:
            public[export] = namespace[export]
            self._bindings.setdefault(export, [])
        register_bindings(self._bindings, self._canonical_names, namespace)
        if name not in exports:
            public[name] = layer
        self._deferred.pop(name, None)

    def _load_all(self):
        for layer in tuple(self._deferred):
            self._load_layer(layer)

    @property
    def __dict__(self):
        self._load_all()
        return super().__dict__

    def __getattr__(self, name):
        for layer, exports in tuple(self._deferred.items()):
            if name in exports:
                return getattr(self._load_layer(layer), name)
        # Another import can publish the name between attribute lookup and this fallback.
        try:
            return super().__dict__[name]
        except KeyError:
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}") from None

    def __setattr__(self, name, value):
        fixed = super().__dict__.get('_fixed_names') or {}
        if name in fixed:
            # (compatibility) a module-level setting that the package cannot apply: refuse it loudly rather
            # than ignore it (constants.FIXED)
            raise AttributeError('pwlsim.%s cannot be changed: it is %s.  Settings that take effect at the next solve: '
                                 '%s' % (name, fixed[name], ', '.join(super().__dict__.get('_tunable_names', ()))))
        if (name in self._deferred and isinstance(value, ModuleType)
                and value.__name__ == self.__package__ + '.' + name):
            self._publish_layer(name, value)
            return
        # A patch must reach every function that can read this binding, including optional features.
        if self._deferred:
            groups = tuple(self._deferred.values())
            if name in self._bindings or any(name in exports for exports in groups):
                self._load_all()
        super().__setattr__(name, value)
        for namespace, key in self._bindings.get(name, ()):
            namespace[key] = value

    def __delattr__(self, name):
        if name in (super().__dict__.get('_fixed_names') or {}):
            raise AttributeError('pwlsim.%s cannot be deleted' % name)
        self._load_all()
        super().__delattr__(name)
        for namespace, key in self._bindings.get(name, ()):
            namespace.pop(key, None)


def install(package, deferred, loaders, layer_setup, canonical_names, state_aliases, fixed=None, tunables=()):
    prefix = package.__package__ + '.'
    layers = [vars(m) for n, m in tuple(sys.modules.items())
              if n.startswith(prefix) and n != __name__ and m is not None]
    package._bindings = {n: [] for n in vars(package) if not n.startswith('__') or n == '__all__'}
    package._canonical_names = canonical_names
    for namespace in layers:
        register_bindings(package._bindings, canonical_names, namespace)
    for name, destination in state_aliases.items():
        package._bindings[name].append(destination)
    package._loaders = loaders
    package._layer_setup = layer_setup
    package._deferred = deferred
    package._fixed_names = dict(fixed or {})
    package._tunable_names = tuple(tunables)
    package.__class__ = _PublicModule
