# Thermal storage with hydronic heating

At a given point in time, the cost of producing heat with an air-to-water heat pump depends on both the price of electricity and the outside weather conditions. Since both of these vary through time, storing heat can be beneficial to shift heat production to times when the thermal price (electricity price / COP) is lowest. We are exploring relatively inexpensive and low-tech ways to store thermal energy in a house's heat pump system: the house's thermal mass, water tanks, and a combination of both.

In general, since the COP of a heat pump drops as the LWT increases, it is best to be using the coolest water temperature possible. When considering a constant thermal price, the optimal behavior is therefore to be constantly producing heat at the RSWT (the SWT that keeps all zones at setpoint when the most active one is in constant heat call).

> **Question:** When storing heat for later use, do we need to produce water warmer than RSWT?

- When storing heat using the house's thermal mass, we do: in order to raise the inside temperature, the heating system must supply heat at a *higher* rate than the rate required to keep the inside temperature stable (i.e. a rate higher than the losses to the outside).

- When storing heat using a stratified water tank, this depends on the tank's volume. 
    - If the tank can contain enough water at RSWT to handle the longest planned discharge, water does not need to be produced any warmer (assuming negligible tank losses).
    - Otherwise, the tank must either be heated warmer than the RSWT, or it must be used in combination with the house's thermal mass. 
    
> **Result:** When storing heat for later use, we should always start by heating the water tank to RSWT. This might not store much heat, but we pay no efficiency penalty for it.

The natural next question is the following:

> **Question:** When a full tank of RSWT water isn't sufficient for the longest planned discharge, what is the most efficient way to store the remaining heat: heating the water tank further, storing heat in the house, or a combination of both?

## Charging the house

The most efficient way to increase the temperature inside the house is to circulate water warmer than RSWT in constant heat call. For a charging window of $N$ hours, assuming a constant load ($Q_{load}$ per hour) the SWT required to store $\Delta Q_{house}^+$ in the house's thermal mass is the one that satisfies the following:

$$
\Delta Q_{house}^+ = N \cdot \big( m_{chc} \cdot c_p \cdot \Delta T_{chc}(SWT) - Q_{load}\big)
$$

Where:
- $Q$ is an amount of heat, in kWh
- $m_{chc}$ is the mass of water circulated through the distribution system during an hour in constant heat call (in kg/h)
- $c_p$ is the heat capacity of water (in kWh/kg/K)
- $\Delta T_{chc}(SWT)$ is the temperature drop accross the distribution system in constant heat call, as a function of the supply water temperature (in degrees Celcius). 

Using previous constant heat call data, we can build a linear regression that accuralely models $\Delta T_{chc}(SWT) = \beta_0 + \beta_1 \cdot SWT$ (as an example, see the figure below). This means we must find the SWT such that:

$$
SWT = \frac{1}{\beta_1} \big(\frac{N \cdot Q_{load} +  \Delta Q_{house}^+}{N \cdot m_{chc} \cdot c_p} - \beta_0\big)
$$

This approach neglects two effects of the house getting warmer during charging:
- The house leaks more heat to the outside, increasing the load. This matters when comparing with storing water in a tank.
- The emitters give off less heat into a warmer room, so warmer SWT is needed.

Of course, the amount of energy that can be stored in the building is limited by the allowed comfort temperature range. We must estimate the thermal mass of the building (in kWh stored per degree Fahrenheit above setpoint) in order to know how much we can store within the building while maintaining comfort requirements.

![Constant heat call regression](images/chc_regression.png)

## Discharging the house

Using supply water colder than required ($SWT<RSWT$) for N hours puts the house in constant heat call, and delivers less heat to the house than its load. The difference between the heating load and the heat given away by the SWT is the amount of energy lost by the building's thermal mass, $\Delta Q_{house}^-$:

$$
\Delta Q_{house}^- = N \cdot \big(Q_{load} - m_{chc}\cdot c_p \cdot \Delta T_{chc}(SWT)\big)
$$

## Charging and discharging the water tank

Raising the temperature of the water inside a tank allows it to store more heat with the same amount of water. For a tank containing a mass $M$ of water, and neglecting losses, the useful heat depends on the average water temperature at the start and end of the discharge:

$$Q_{useful} \approx M \cdot c_p \cdot (\bar{T}_{start} - \bar{T}_{end})$$

To get the most heat out of a given tank, we must maximize the temperature drop it sees. This temperature drop depends heavily on the discharge method (reduced flow, bursts of hot water directly into the house, or injection mixing). 

Importantly, the useful heat grows faster than the tank's temperature: hotter water can be circulated on average more slowly in the house (either at constant low flow or in bursts), which results in colder return water temperatures.

The discharge ends when the water leaving the top of the tank falls below RSWT. Stirring the tank makes the top temperature drop below RSWT sooner than when it is fully stratified, and the heat left inside can't be used to heat the house until the heat pump turns on again.

>Result: To store heat in hot water using the lowest possible temperatures, we must determine the discharge method that maximizes the temperature drop seen by the tank. This means preserving stratification as much as possible, as well as minimizing the temperature of the water coming back to the tank.

Depending on the characteristics of the building (e.g., emitter sizing and pump speeds), maximizing the temperature drop seen by the tank means finding the best of the following alternatives:
- A slowed-down distribution pump: a constant, low flow of hot water. The most dependable way to get a cold return, as long as every radiator or zone still gets enough heat.
- Infrequent bursts of hot water sent directly to the house: the water cools while it sits in the emitters between calls. This works best with emitters that hold a lot of water and short calls.
- A mixing valve: blends return water into the supply to lower its temperature. Set to RSWT with full flow through the house, it usually gives the warmest return of the three. Set as a cap above RSWT, or paired with a slower pump, it can still give a cold return.

### What this means

It is best 

To store an additional $\Delta Q_{house}$ in the building, 



<!-- ## Other thoughts

- When combining with the house's thermal mass, stored water can be useful anywhere above room temperature. 
- Another important question: do we allow the tanks to go any colder than RSWT? When we a storage than seperate to a buffer tank, it's fine to coold the storage further. But when we only have a buffer tank, then when we start the heat pump again we need to be immediately providnig water at RSWT or above. So the tank can not drop any colder than RSWT-heat pump DeltaT. Actually this depends on the relative flow rate of the primary and dist pumps and what we could get out of the sieg loop.
-First, this is also a question of time. To charge the building by 2degF efficiently, one must be in contant heat call. You can use water just above RSWT, or much higher, the difference is how fast the zones will heat up. Hotter zones leak more and the load increases. The tanks on the other hand are very well insulated, possibly much better insulated than the house, and their losses still contribute to heating the house. -->