"""The five auxiliary function symbols, as functions of SymPy with a fixed number of arguments."""
from sympy import Function

# We introduce a new class FixedArityFunction to represent symbolically functions with a fixed arity.
# The original symbolic function class of sympy does not as far as we know impose a fixed arity.
# The 5 basic function symbols of the paper are implemented as FixedArityFunctions.
class FixedArityFunction(Function):
    nargs = None
    name = ""

    @classmethod
    def eval(cls, *args) -> None:
        if not (cls.nargs is None) and not (len(args) in cls.nargs): # for some reason this becomes a set rather than an integer so I have to use in
            raise TypeError(f"Number input arguments {len(args)} doesn't match {cls.nargs}")
        return super().eval(*args)
    
def make_function(name, k : int):
    return type(
        name,
        (FixedArityFunction,),
        {"nargs": k, "name":name}
    )

# Instantiate functions here
sigma = make_function(r"\sigma",1)
rho = make_function(r"\rho", 1)
xi = make_function(r"\xi",1)
delta = make_function(r"\delta", 1)
nu = make_function(r"\nu", 2)

if __name__ == "__main__":
    from sympy import symbols,pprint

    def test_sigma():
        xs = symbols("x:2")

        pprint(sigma(xs[0]))

        try:
            pprint(sigma(*xs))
        except TypeError:
            assert True
        else:
            assert False

    def test_nu():
        xs = symbols("x:2")

        pprint(nu(*xs))

        try:
            pprint(nu(xs[0]))
        except TypeError:
            assert True
        else:
            assert False

    def test_faf():
        k = 10
        fs = symbols("f:10")

        t = make_function(r"\t", 10)

        pprint(t(*fs))


    test_sigma()
    test_nu()
    test_faf()
