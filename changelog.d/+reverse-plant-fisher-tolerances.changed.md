`plant_fisher_information` and `plant_rank_sensor_sets` with `mode="reverse"`
solve the plant to the `rtol` and `atol` given in `sensitivity_options`, as the
forward mode does, so the two modes agree at a tolerance other than the
default. They were ignored in the reverse mode before.
