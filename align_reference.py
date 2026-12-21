#!/usr/bin/env python3
"""Align equilibrium geometry, Hessian and reference velocities to an XYZ frame."""
import argparse
from pathlib import Path

import numpy as np

# Nominal isotope masses (amu); override to match the dynamics if necessary.
MASSES = {'H': 1., 'D': 2., 'H1': 2., 'C': 12., 'N': 14., 'O': 16.,
          'F': 19., 'P': 31., 'S': 32., 'Cl': 35., 'Br': 79., 'I': 127.}


def read_xyz(path, last=False):
    """Read a single XYZ frame, or the final frame of a trajectory."""
    frames = 0
    with Path(path).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            n = int(line)
            if n <= 0 or not stream.readline():
                raise ValueError(f'Invalid XYZ header in {path}')
            rows = [stream.readline().split() for _ in range(n)]
            if any(len(row) < 4 for row in rows):
                raise ValueError(f'Incomplete XYZ frame in {path}')
            symbols = [row[0] for row in rows]
            xyz = np.array([row[1:4] for row in rows], dtype=float)
            if not np.isfinite(xyz).all():
                raise ValueError(f'Nonfinite coordinates in {path}')
            frames += 1
            if not last and frames > 1:
                raise ValueError(f'Expected one equilibrium frame in {path}')
    if not frames:
        raise ValueError(f'No XYZ frames in {path}')
    return symbols, xyz


def read_hessian(path, ncart):
    """Read DragonBall Hessian: packed lower triangle, ignoring blank records."""
    lines = Path(path).read_text().splitlines()
    values = np.array([float(x.replace('D', 'E').replace('d', 'e'))
                       for line in lines for x in line.split()])
    idx = np.tril_indices(ncart)
    if values.size != len(idx[0]) or not np.isfinite(values).all():
        raise ValueError(f'Invalid packed Hessian in {path}')
    hessian = np.zeros((ncart, ncart))
    hessian[idx] = values
    hessian[idx[1], idx[0]] = values
    return hessian


def align_geometry(eq, target, masses):
    """Return aligned XYZ (N,3) and active column-vector rotation (3,3)."""
    masses = np.asarray(masses, dtype=float)
    if (eq.shape != target.shape or eq.shape != (len(masses), 3)
            or not np.isfinite(masses).all() or np.any(masses <= 0)):
        raise ValueError('Incompatible coordinates or invalid masses')
    ceq = np.average(eq, axis=0, weights=masses)
    ct = np.average(target, axis=0, weights=masses)
    x, y = eq - ceq, target - ct
    u, s, vt = np.linalg.svd(x.T @ (masses[:, None] * y))
    if s[0] == 0 or s[1] <= 1e-12 * s[0]:
        raise ValueError('Rotation is underdetermined for collinear geometry')
    sign = np.eye(3)
    sign[-1, -1] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ sign @ u.T
    return x @ rotation.T + ct, rotation


def aligned_path(path):
    path = Path(path)
    return path.with_name(path.stem + '_aligned' + path.suffix)


def align_reference(eq_path, hess_path, target_path, masses=None,
                    velocity_path=None):
    """Write aligned copies; masses in amu, in input atom order."""
    symbols, eq = read_xyz(eq_path)
    target_symbols, target = read_xyz(target_path, last=True)
    if symbols != target_symbols:
        raise ValueError('Atom labels/order differ between XYZ files')
    if masses is None:
        masses = [MASSES[s] for s in symbols]
    aligned, rotation = align_geometry(eq, target, masses)
    hessian = read_hessian(hess_path, eq.size)
    transform = np.kron(np.eye(len(symbols)), rotation)
    rotated = transform @ hessian @ transform.T
    rotated = (rotated + rotated.T) / 2
    geo_out, hess_out = aligned_path(eq_path), aligned_path(hess_path)
    outputs = [geo_out, hess_out]
    inputs = {Path(p).resolve() for p in (eq_path, hess_path, target_path)}
    if velocity_path is not None:
        vel_symbols, velocities = read_xyz(velocity_path)
        if vel_symbols != symbols:
            raise ValueError('Atom labels/order differ in reference velocities')
        rotated_velocities = velocities @ rotation.T
        vel_out = aligned_path(velocity_path)
        outputs.append(vel_out)
        inputs.add(Path(velocity_path).resolve())
    if (any(p.resolve() in inputs for p in outputs)
            or len({p.resolve() for p in outputs}) != len(outputs)):
        raise ValueError('Output would overwrite an input file')
    with geo_out.open('w') as stream:
        stream.write(f'{len(symbols)}\nAligned equilibrium geometry\n')
        for symbol, row in zip(symbols, aligned):
            stream.write(f'{symbol:3s}' + ''.join(f' {v:18.10f}' for v in row) + '\n')
    with hess_out.open('w') as stream:
        stream.write('\n\n')
        for v in rotated[np.tril_indices(eq.size)]:
            stream.write(f'{v:20.10E}'.replace('E', 'D') + '\n')
    rmsd = np.sqrt(np.average(np.sum((aligned-target)**2, axis=1), weights=masses))
    angle = np.degrees(np.arccos(np.clip((np.trace(rotation)-1)/2, -1, 1)))
    print(f'Rotation angle: {angle:.6f} deg; aligned RMSD: {rmsd:.8f} angstrom')
    print(f'Written: {geo_out}\nWritten: {hess_out}')
    if velocity_path is not None:
        with vel_out.open('w') as stream:
            stream.write(f'{len(symbols)}\nAligned reference velocities\n')
            for symbol, row in zip(symbols, rotated_velocities):
                stream.write(f'{symbol:3s}' + ''.join(
                    f' {v:22.14E}' for v in row) + '\n')
        print(f'Written: {vel_out}')
    return tuple(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('equilibrium', type=Path)
    parser.add_argument('hessian', type=Path)
    parser.add_argument('target', type=Path, help='XYZ snapshot or trajectory (last frame)')
    parser.add_argument('--velocity', type=Path, required=True,
                        help='Original reference velocity XYZ file')
    parser.add_argument('--masses', type=float, nargs='+', help='Atomic masses in amu')
    args = parser.parse_args()
    align_reference(args.equilibrium, args.hessian, args.target, args.masses,
                    velocity_path=args.velocity)


if __name__ == '__main__':
    main()
