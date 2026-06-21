from __future__ import annotations
import numpy as np
import numpy.typing as npt
from typing import ClassVar, Callable
from dataclasses import dataclass, field
import copy

# Domain and codomain classes

@dataclass
class Mesh:
    """Mesh for finite difference methods in n dimensions with N points"""
    
    ndim: int
    bounds: npt.NDArray[np.float64]
    N: npt.NDArray[np.int64]
    coords: list[npt.NDArray[np.float64]] | None = None

@dataclass
class UniformMesh(Mesh):
    """Uniform mesh for finite difference methods in n dimensions with N points"""

    dS: npt.NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        self.dS = np.divide(self.bounds[:, 1] - self.bounds[:, 0], self.N - 1)
        self.coords = []
        for i in range(self.ndim):
            self.coords.append(np.linspace(self.bounds[i, 0], self.bounds[i, 1], self.N[i]))

@dataclass
class Field:
    """Field defined on a mesh"""

    mesh: Mesh
    data: npt.NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        if self.data is None:
            self.data = np.zeros(self.mesh.N)

# Operator functions

def first_derivative(field: Field, mesh: Mesh, axis: int) -> npt.NDArray[np.float64]:
    """First derivative of a field along a given axis using central differences"""
   
    fv = np.moveaxis(field.data, axis, 0)
    h = np.diff(mesh.coords[axis], 1)
    
    print(axis, fv.strides)

    hl = h[:-1]
    hr = h[1:]

    shape = (len(hl),) + (1,) * (fv.ndim - 1)
    hl = hl.reshape(shape)
    hr = hr.reshape(shape)
    
    out = np.zeros_like(fv)

    out[1:-1] = (
        hl**2 * (fv[2:] - fv[1:-1])
        + hr**2 * (fv[1:-1] - fv[:-2])
    ) / (hl * hr * (hl + hr))

    return np.moveaxis(out, 0, axis)

def second_derivative(field: Field, mesh: Mesh, axis: int) -> npt.NDArray[np.float64]:
    """Second derivative of a field along a given axis using central differences"""
   
    fv = np.moveaxis(field.data, axis, 0)
    h = np.diff(mesh.coords[axis], 1)

    hl = h[:-1]
    hr = h[1:]

    shape = (len(hl),) + (1,) * (fv.ndim - 1)
    hl = hl.reshape(shape)
    hr = hr.reshape(shape)
    
    out = np.zeros_like(fv)

    out[1:-1] = (
        2 / (hl + hr)
        * (
            (fv[2:] - fv[1:-1]) / hr
            - (fv[1:-1] - fv[:-2]) / hl
        )
    )

    return np.moveaxis(out, 0, axis)

def grad(field: Field, mesh: Mesh) -> npt.NDArray[np.float64]:
    """Laplacian of a field defined on a grid"""

    return np.stack([
        first_derivative(field, mesh, axis=axis)
        for axis in range(field.data.ndim)
    ], axis=0)

def laplacian(field: Field, mesh: Mesh) -> npt.NDArray[np.float64]:
    """Laplacian of a field defined on a grid"""

    return sum(
        second_derivative(field, mesh, axis=axis)
        for axis in range(field.data.ndim)
    )