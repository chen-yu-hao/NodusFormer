"""Evaluate one lithium walker with the default native NodusFormer backend."""

from nodusformer import make_nodusformer


def main():
    net = make_nodusformer((2, 1), [3.0])
    params = net.init(42)
    energy = net.local_energy(
        params,
        positions=[0.5, 0.1, 0.2, -0.4, 0.6, 0.1, 0.2, -0.7, 0.3],
        atoms=[[0.0, 0.0, 0.0]],
    )
    print(f"Li local energy ({net.backend}, {net.precision}) = {energy:.6f} Ha")


if __name__ == '__main__':
    main()
