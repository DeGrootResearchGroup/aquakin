A model's time unit is read from the units of its rates. A parameter that is per time
but is not a rate constant, such as a light half-saturation in `umol/m2/s`, left
`model.time_unit` undetermined, and a plant on another clock then ran the model's rates
unconverted, 24 times too fast on an hourly plant.
