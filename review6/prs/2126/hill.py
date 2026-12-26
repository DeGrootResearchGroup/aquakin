from dataclasses import dataclass
import aquakin
from aquakin.core.kernels import safe_pow

@dataclass(frozen=True)
class HillNode(aquakin.RateFunction):
    X: aquakin.ASTNode
    K: aquakin.ASTNode
    n: aquakin.ASTNode

    KIND = "hill"            # a unique identifier, usually the function name
    FUNCTION_NAME = "hill"   # how it is spelled in a rate expression

    @staticmethod
    def op(o):               # ONE tuple: the fields in order
        x, k, n = o
        xn = safe_pow(x, n)  # x**n, with a finite derivative at x = 0
        return xn / (safe_pow(k, n) + xn)

aquakin.register_rate_function(HillNode)
