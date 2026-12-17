import os
import resource

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
from numpy.polynomial.legendre import leggauss, legint, legvander
from scipy.linalg import eigvalsh
from scipy.special import jn_zeros, jv


def disk():
    order = np.arange(60)
    roots = np.array([jn_zeros(index, 24) for index in range(61)])
    weight = 1 + (order != 0).astype(int)
    laplace = np.sort(np.repeat(roots[:-1], weight, axis=0).ravel())
    plate = np.sort(np.repeat(roots[1:], weight, axis=0).ravel())
    print('disk: k, sqrt(lambda[k+1]), sqrt(Lambda[k])')
    for index in range(1, 9):
        print(index, laplace[index], plate[index - 1])
    for freq in [2.6, 3.8, 4.0, 5.4, 8.1, 15.7, 39.2]:
        diff = np.sum(laplace < freq) - np.sum(plate <= freq)
        boundary = -freq * jv(order + 1, freq) / jv(order, freq)
        assert diff == weight[boundary > 0].sum() == np.sum(roots[:2] < freq)
        print('disk frequency, gap, positive index:', freq, diff, weight[boundary > 0].sum())
    for freq in roots[1:5, 0]:
        diff = np.sum(laplace < freq) - np.sum(plate <= freq)
        gain = -freq * jv(order + 1, freq) * jv(order, freq)
        index = weight[gain > 1e-12].sum()
        assert index == diff
        print('disk common pole, strict gap, wave index:', freq, diff, index)


def square_boundary(energy, size):
    modes = np.arange(1, size + 1)
    parity = (-1.) ** (modes + 1)
    trans = np.sqrt(energy - modes**2 + 0j)
    same = np.diag((trans / np.tan(np.pi * trans)).real)
    opposite = np.diag((-trans / np.sin(np.pi * trans)).real)
    adjacent = -2 * np.outer(modes, modes) / (np.pi * (np.add.outer(modes**2, modes**2) - energy))
    sides = np.block([[same, opposite], [opposite, same]])
    corner = np.block([[adjacent, parity[:, None] * adjacent],
                       [adjacent * parity, adjacent * np.outer(parity, parity)]])
    return np.block([[sides, corner], [corner.T, sides]])


def square_ritz(size):
    points, weights = leggauss(size + 6)
    curvatures = np.eye(size + 2)[:, 2:]

    def gram(integrations):
        coeff = legint(curvatures, m=integrations, lbnd=-1, scl=np.pi / 2)
        basis = legvander(points, size + 1 + integrations) @ coeff
        return basis.T @ (weights[:, None] * basis)

    mass, grad, hess = gram(2), gram(1), gram(0)
    stiff = np.kron(hess, mass) + 2 * np.kron(grad, grad) + np.kron(mass, hess)
    norm = np.kron(grad, mass) + np.kron(mass, grad)
    return eigvalsh(stiff, norm, subset_by_value=(0, 110))


def square_waves(energy, size=128, count=48):
    angles = (np.arange(count) + 0.137) * (2 * np.pi / count)
    modes = np.arange(1, size + 1)
    freq = np.sqrt(energy) * np.stack((np.cos(angles), np.sin(angles)))

    def integral(values):
        return np.pi * np.exp(0.5j * np.pi * values) * np.sinc(values / 2)

    def sine_coeff(values):
        return (integral(values + modes[:, None]) - integral(values - modes[:, None])) / (1j * np.sqrt(2 * np.pi))

    mass = np.prod(integral(freq[:, None, :] - freq[:, :, None]), axis=0)
    coeff = sine_coeff(freq[0])[:, None, :] * sine_coeff(freq[1])[None, :, :]
    coeff /= np.sqrt(np.add.outer(modes**2, modes**2))[:, :, None]
    coeff = coeff.reshape(-1, count)
    gain = energy**2 * (coeff.conj().T @ coeff) - energy * mass
    return np.sum(eigvalsh(gain) > 1e-7)


def square():
    modes = np.arange(1, 24)
    laplace = np.add.outer(modes**2, modes**2).ravel()
    plate = square_ritz(24)
    harmonic = square_boundary(0., 64)
    for energy in (2.3, 4.9, 5.1, 6.6, 9.8, 17.4, 28.5, 43.6, 67.5, 99.5):
        diff = np.sum(laplace < energy) - np.sum(plate <= energy)
        boundary = square_boundary(energy, 64) - harmonic
        index = np.sum(eigvalsh(boundary) > 1e-8)
        print('square energy, Ritz gap, boundary positive index:', energy, diff, index)
        assert index == diff
    for energy in (2., 5., 8., 10., 13., 17., 25., 50., 65., 85.):
        diff = np.sum(laplace < energy) - np.sum(plate <= energy)
        index = square_waves(energy)
        print('square pole, strict Ritz gap, wave index:', energy, diff, index)
        assert index == diff


def chain(angles):
    cot = 1 / np.tan(angles)
    diagonal = -cot[1:] - cot[:-1]
    off = -cot[1:-1] + 1j
    return np.diag(diagonal) + np.diag(off, -1) + np.diag(off.conj(), 1)


def chains():
    for angles in (np.full(4, np.pi / 3), np.full(4, np.pi / 5),
                   np.array([0.4, 1.2, 1.2, 1.2]), np.array([1., 1., 1., 1.])):
        print('angles and top gain:', angles, eigvalsh(chain(angles))[-1])
    random = np.random.default_rng(1346)
    for angles in random.uniform(0.001, np.pi / 2, (2000, 4)):
        assert (angles.sum() > np.pi) == (eigvalsh(chain(angles))[-1] > 0)


def strips():
    for height in (1.25 * np.pi, 1.5 * np.pi, 5., 8., 19., 50., 100.):
        fundamental = (np.pi / height)**2
        for energy in (1., 1.01, 2.):
            edge = energy - fundamental
            points = np.linspace(edge - fundamental**2 / 4, edge, 101)
            lower = 4 * fundamental + 2 * points - energy + points * (points - energy) / fundamental
            assert np.min(lower) > 0 and np.min(points) > 0
        print('strip height and squared-frequency loss interval:', height, fundamental**2 / 4)


if __name__ == '__main__':
    disk()
    square()
    chains()
    strips()
    print('peak RSS (macOS bytes)', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
