import resource

from check_models import chain, np
from scipy.fft import dst
from scipy.integrate import trapezoid


def geometry(shape, radius):
    if shape == 'disk':
        angle = 2 * np.pi / 5
        theta = 2 * angle * np.arange(4)
        contacts = radius * np.column_stack((np.cos(theta), np.sin(theta)))
        inward = -contacts / radius
        grid = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
        outward = np.column_stack((np.cos(grid), np.sin(grid)))
        points = radius * outward
    else:
        angle = np.arctan(4.)
        contacts = np.pi * radius * np.column_stack((np.arange(4) / 4 + 1 / 8, np.arange(4) % 2))
        inward = np.column_stack((np.zeros(4), (-1.)**np.arange(4)))
        grid = np.linspace(0, np.pi * radius, 2049)
        bottom = np.column_stack((grid, np.zeros_like(grid)))
        top = bottom + np.array([0., np.pi * radius])
        points = np.vstack((bottom, top, bottom[:, ::-1], top[:, ::-1]))
        outward = np.repeat([[0., -1.], [0., 1.], [-1., 0.], [1., 0.]], len(grid), axis=0)
    return angle, contacts, inward, points, outward


def beam(points, normals, origin, directions, amplitudes):
    fields = np.zeros((len(points), 2), dtype=complex)
    for start in range(0, len(points), 200):
        block = slice(start, start + 200)
        phase = np.exp(1j * ((points[block] - origin) @ directions.T))
        fields[block, 0] = phase @ amplitudes
        fields[block, 1] = (1j * phase * (normals[block] @ directions.T)) @ amplitudes
    return fields


def harmonic_square(trace):
    count = trace.shape[1] - 1
    linear = np.linspace(0, 1, count + 1)
    corners = trace[:2, [0, -1]]
    residual = trace - trace[:, :1] * (1 - linear) - trace[:, -1:] * linear
    hor = np.diff(corners, axis=1).ravel()
    vert = np.diff(corners, axis=0).ravel()
    normal = np.array([-vert, vert, -hor, hor])
    cross = 2 * np.real(np.sum(trapezoid(residual.conj() * (normal[:, :1] * (1 - linear)
                                                        + normal[:, -1:] * linear), linear)))
    bilinear = sum((np.vdot(pair, pair).real + (pair[0] * pair[1].conjugate()).real) / 3
                   for pair in (hor, vert))
    coeff = dst(residual[:, 1:-1], type=1, axis=1) / count
    modes = np.arange(1, count)
    phase = (-1.) ** (modes + 1)
    diag = np.sum(abs(coeff)**2 * (np.pi * modes / 2 / np.tanh(np.pi * modes)))
    small = np.pi * modes[:180]
    opp = -np.real(np.sum(coeff[::2, :180].conj() * coeff[1::2, :180] * (small / np.sinh(small))))
    adj = 0.
    for start in range(0, len(modes), 200):
        block = slice(start, start + 200)
        kernel = -np.outer(modes[block], modes) / np.add.outer(modes[block]**2, modes**2)
        pair = (coeff[0, block, None].conj() + coeff[1, block, None].conj() * phase) * (
            coeff[2] + phase[block, None] * coeff[3])
        adj += 2 * np.sum(kernel * pair).real
    return cross + bilinear + diag + opp + adj


def reflected_field(shape, radius, displacement=0.):
    angle, contacts, inward, points, normals = geometry(shape, radius)
    directions = np.diff(contacts, axis=0)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    gains, coeff = np.linalg.eigh(chain(np.full(4, angle)))
    grid, step = np.linspace(-0.4, 0.4, 501, retstep=True)
    offset = np.arange(-radius * 0.45, radius * 0.45, 0.25)
    rotation = np.array([[0., -1.], [1., 0.]])
    center = (contacts[1] + contacts[2]) / 2 + displacement * (rotation @ directions[1])
    directions_mid = np.outer(np.sqrt(1 - grid**2), directions[1]) + np.outer(grid, rotation @ directions[1])
    profile = np.exp(-grid**2 * radius / 2)
    weights = profile * step / np.sqrt(2 * np.pi * step * np.sum(profile**2 * np.sqrt(1 - grid**2)))
    mid = beam(points, normals, center, directions_mid, weights)
    total = mid * coeff[1, -1]
    for hit, ray, sign in [(1, 0, -1), (2, 2, 1)]:
        tangent = rotation @ inward[hit]
        if shape == 'disk':
            graph = radius - np.sqrt(radius**2 - offset**2)
        else:
            graph = np.zeros_like(offset)
        patch = np.outer(offset, tangent) + np.outer(graph, inward[hit])
        ref = np.exp(1j * ((patch + contacts[hit] - center) @ directions_mid.T)) @ weights
        tangential = directions[ray] @ tangent + 1.52 * grid
        cone = np.outer(tangential, tangent) + sign * np.outer(np.sqrt(1 - tangential**2), inward[hit])
        reflected = np.exp(-1j * (cone @ patch.T)) @ ref * (0.25 * 1.52 * step / (2 * np.pi))
        total += coeff[ray, -1] * beam(points, normals, contacts[hit], cone, reflected)
    return total, gains[-1]


def boundary_gain(shape, radius, total):
    if shape == 'disk':
        flux = 2 * np.pi * radius * np.real(np.mean(total[:, 0].conj() * total[:, 1]))
        spectrum = np.fft.fft(total[:, 0], norm='forward')
        energy = 2 * np.pi * np.sum(abs(spectrum)**2 * abs(np.fft.fftfreq(len(spectrum)) * len(spectrum)))
    else:
        trace, derivative = total.reshape(4, -1, 2).transpose(2, 0, 1)
        flux = np.sum(trapezoid(np.real(trace.conj() * derivative), dx=np.pi * radius / (trace.shape[1] - 1)))
        energy = harmonic_square(trace)
    return flux, energy


def check(shape, radius):
    total, prediction = reflected_field(shape, radius)
    flux, energy = boundary_gain(shape, radius, total)
    print(shape, radius, 'flux, harmonic cost, net, predicted:', flux, energy, flux - energy, prediction)
    assert flux - energy > 0
    if radius == 500:
        fields = [reflected_field(shape, radius, -36.)[0], total, reflected_field(shape, radius, 36.)[0]]

        def gain(field):
            flux, cost = boundary_gain(shape, radius, field)
            return flux - cost

        matrix = np.diag([gain(field) for field in fields]).astype(complex)
        for left in range(3):
            for right in range(left + 1, 3):
                base = matrix[left, left] + matrix[right, right]
                real = (gain(fields[left] + fields[right]) - base) / 2
                imag = (base - gain(fields[left] + 1j * fields[right])) / 2
                matrix[left, right] = real + 1j * imag
                matrix[right, left] = real - 1j * imag
        eigenvalues = np.linalg.eigvalsh(matrix)
        print(shape, 'three-wave gain eigenvalues:', eigenvalues)
        assert eigenvalues[0] > 0


if __name__ == '__main__':
    for model in ('disk', 'square'):
        for scale in (100, 300, 500):
            check(model, scale)
    print('peak RSS (macOS bytes)', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
