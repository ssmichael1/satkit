# User-Defined Forces

The propagator gets drag, radiation pressure and any additional acceleration from the `SatProperties` it is given. `SatPropertiesSimple` holds constants and a list of constant-acceleration thrust arcs; for anything that depends on time or state, implement the `orbitprop::SatProperties` trait on your own type. The [User-Defined Forces](../guide/forces.md#user-defined-forces) section of the force-model guide describes the mechanism for both languages; this page shows the Rust side.

## The trait

| Method | Returns | Used for |
|---|---|---|
| `cd_a_over_m(&self, time, state)` | $C_D A/m$ [m²/kg] | drag; required |
| `cr_a_over_m(&self, time, state)` | $C_R A/m$ [m²/kg] | cannonball radiation pressure; required |
| `thrust_accel(&self, time, pos, vel)` | `Option<Vector3>`, GCRF [m/s²] | added to the acceleration as returned: any force, not only thrust; default `None` |
| `srp_ecom(&self, time, state)` | `Option<EcomParams>` | ECOM radiation pressure; default `None` |

`time` is an `&Instant`, `state` an `&SimpleState` (GCRF position and velocity as a 6-vector), and `pos` and `vel` `&Vector3`s in GCRF. Return 0 from `cd_a_over_m` and `cr_a_over_m` for no drag or radiation pressure. Pass an instance as `Some(&props)` to `propagate` or `SatState::propagate`, as for `SatPropertiesSimple`.

There is no base class to call into: to keep the constants and thrust arcs of a `SatPropertiesSimple` and change one term, hold one in your type and forward the other methods to it.

## Things to know

- **Frame.** `thrust_accel` must return GCRF. For a vector in RTN, NTW or LVLH, multiply it by `frametransform::to_gcrf(frame, pos, vel)?` (or `rtn_to_gcrf`, `ntw_to_gcrf`, `lvlh_to_gcrf`).
- **Mutability and errors.** The methods take `&self` and return values, not `Result`s, and the propagator uses what they return without checking it. To record a fault (a value out of range, a lookup that failed), store it in a `Cell` or `Mutex` in your type and check it after `propagate` returns.
- **When they are called.** At every force evaluation, several per integration step, so keep them cheap. `cd_a_over_m` is only called within 1,000 km of the Earth's equatorial radius, and a value of 1e-6 m²/kg or less turns drag off.
- **Smoothness.** The adaptive integrators assume a smooth force. For a force that switches on or off, propagate up to the switch time and start a new propagation there.
- **State transition matrix.** The acceleration from `thrust_accel` contributes no partial derivatives, so the STM and a propagated covariance do not include its dependence on the state.

## Example

An electric thruster gives a constant force, and the spacecraft gets lighter as it uses propellant, so its acceleration grows. The built-in thrust arcs are constant accelerations; this implements `thrust_accel` instead, and compares the orbit raise with the analytic low-thrust spiral ([Edelbaum 1961](../guide/references.md#edelbaum1961)).

```rust
--8<-- "examples/user_force.rs"
```

```text
$ cargo run --release --example user_force
propellant 2.94 kg/day; mass 170.6 kg of 200 kg after 10 days
1680 accepted steps, final altitude 7634 km
final semi-major axis: 14017.7 km (trait), 14017.6 km (analytic), 13136.0 km (constant arc)
largest trait - analytic difference: 79 m
```

The trait follows the analytic spiral to within 80 m over a raise of more than 7,000 km; the remaining difference is the error of the nearly-circular approximation, not of the propagation. The constant-acceleration arc ends almost 900 km low because it ignores the 15% of the mass that was burned.

## See also

- [Force Model](../guide/forces.md), section [User-Defined Forces](../guide/forces.md#user-defined-forces), and the [User-Defined Forces](../tutorials/user-defined-forces.ipynb) tutorial, which works through the same thruster in Python.
- [Numerical Propagation](propagation.md) and [Maneuvers and Covariance](satstate.md).
- [`SatProperties`](https://docs.rs/satkit/latest/satkit/orbitprop/trait.SatProperties.html) on docs.rs.
