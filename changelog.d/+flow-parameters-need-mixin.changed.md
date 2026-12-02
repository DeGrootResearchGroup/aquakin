A custom plant unit gets plant parameters for its operating settings only by
inheriting `FlowParameterized`; a unit that defines `flow_param_defaults`
without it no longer gets a parameter block.
