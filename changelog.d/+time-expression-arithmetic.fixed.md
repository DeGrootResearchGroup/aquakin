Expressions of time and control laws now always do their arithmetic in JAX. A
division by zero gives `inf`, as it does inside a solve, instead of raising
`ZeroDivisionError` when the expression is evaluated at a plain Python number
(`compile_time_expression("1/t")(0.0)`) or divides by a zero constant
(`"Kp / Ti"` with `Ti = 0`).
