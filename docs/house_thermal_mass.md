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

## Storing heat in the house

By allowing the inside temperature to fluctuate above and below setpoint, the house can be used as a thermal storage. The amount of energy that can be stored in this way is of course limited by how far above and below setpoint the zones are allowed to be in our service agreement with the residents. 

### General

Over N hours, the change in energy stored inside the house's thermal mass is the sum of the hourly difference between the heat supplied by the distribution system ($Q_{dist}$) and the heat lost to the outside ($Q_{load}$).

$$
\Delta Q_{house} = \sum_{t=0}^{N-1} \big(Q_{dist}(t) - Q_{load}(t)\big)
$$

During an hour in constant heat call ("chc"), the heat supplied by the distribution system is given by:

$$
Q_{dist, chc}(t) = m_{chc} \cdot c_p \cdot \Delta T_{chc}(SWT(t))
$$

Where $m_{chc}$ is the mass of water circulated through the distribution system during an hour in constant heat call (in kg/h), $c_p$ is the heat capacity of water (in kWh/kg/K), and $\Delta T_{chc}$ is the temperature drop in constant heat call (in K), as a function of the SWT.

Using field data, we can build a linear regression $\Delta T_{chc}(SWT) = \beta_0 + \beta_1 \cdot SWT$ that accurately models the temperature drop as a function of the SWT (see the figure below for an example).

![Constant heat call regression](images/chc_regression.png)

It is worth noting that this model neglects two consequences of the house getting warmer/colder as we use it as a thermal storage: the load will increase/decrease as the house will leak more/less to the outside; and the emitters will give off less/more heat in a warmer/colder zone for the same SWT.

### Charging

To increase the house's temperature, the distribution system must provide more heat than the load. This is most efficiently done by increasing the flow rate to constant heat call, and increasing the supply water temperature. We can therefore use the equations above to determine the amount of heat this can store in the house.

### Discharging

While the house's zones are above setpoint, the thermostats will issue no heat calls. During this period, the house will therefore receive no energy from the distribution system ($Q_{dist}(t)=0$ in the equations above).

Once the zones are back at setpoint, the thermostats will start calling for heat again. If the supply water is colder than required ($SWT\leq RSWT$), the house will be in constant heat call, so we can again use the equations above to determine the heat lost by the house. Otherwise, the thermostats will keep the zones at setpoint.

## Storing heat in the water tank

Raising the temperature of the water inside the tank allows it to store more heat with the same amount of water. For a tank containing a mass $m_{tank}$ of water, and neglecting losses, the useful heat depends on the average water temperature at the start and end of the discharge:

$$
\Delta Q_{tank} = m_{tank} \cdot c_p \cdot (\bar{T}_{start} - \bar{T}_{end})
$$

To get the most heat out of a given tank (and therefore maximize the potential discharge duration), we must maximize the temperature drop it sees. This temperature drop depends heavily on the discharge method (continuous hot water to the house at low flow, bursts of hot water to the house, or injection mixing). 

Importantly, the useful heat grows faster than the tank's temperature: hotter water can be circulated on average more slowly in the house (either at constant low flow or in bursts), which results in colder return water temperatures.

The discharge ends when the water leaving the top of the tank falls below RSWT. Stirring the tank makes the top temperature drop below RSWT sooner than when it is fully stratified, and the heat left inside can't be used to heat the house until the heat pump turns on again.

>Result: To store heat in hot water using the lowest possible temperatures, we must determine the discharge method that maximizes the temperature drop seen by the tank. This means preserving stratification as much as possible, as well as minimizing the temperature of the water coming back to the tank.

Depending on the characteristics of the building (e.g., emitter sizing and pump speeds), maximizing the temperature drop seen by the tank means finding the best of the following alternatives:
- A slowed-down distribution pump: a constant, low flow of hot water. The most dependable way to get a cold return, as long as every radiator or zone still gets enough heat. We can find that mass flow rate based on MCPDT
- Infrequent bursts of hot water sent directly to the house: the water cools while it sits in the emitters between calls. This works best with emitters that hold a lot of water and short calls.
- A mixing valve: blends return water into the supply to lower its temperature. Set to RSWT with full flow through the house, it usually gives the warmest return of the three. Set as a cap above RSWT, or paired with a slower pump, it can still give a cold return.

The FLO already has a way of knowing about this but it is computationally expensive and imprecise. would be actually quite easier to use a mixing valve or a slowed down dist pump. Or find a method to better determine the RWT.

## Once the tank is at RSWT, is it more efficient to charge the house or the tank first? 

Let's say we need to store for 5 hours at 3 kWh load, so 15 kWh.

- How much heat can we store in the house within the given comfort constraints?
- How hot must the SWT be to heat the house to store 15 kWh? Depends on the house's DeltaT curve
- How hot must the tanks be to store 15 kWh?

<!-- ## Other thoughts

- When combining with the house's thermal mass, stored water can be useful anywhere above room temperature. 
- Another important question: do we allow the tanks to go any colder than RSWT? When we a storage than seperate to a buffer tank, it's fine to coold the storage further. But when we only have a buffer tank, then when we start the heat pump again we need to be immediately providnig water at RSWT or above. So the tank can not drop any colder than RSWT-heat pump DeltaT. Actually this depends on the relative flow rate of the primary and dist pumps and what we could get out of the sieg loop.
-First, this is also a question of time. To charge the building by 2degF efficiently, one must be in contant heat call. You can use water just above RSWT, or much higher, the difference is how fast the zones will heat up. Hotter zones leak more and the load increases. The tanks on the other hand are very well insulated, possibly much better insulated than the house, and their losses still contribute to heating the house. -->