import numpy as np
import ufl
from dolfinx import fem, mesh
from ufl import dx, grad, inner
from mpi4py import MPI
from petsc4py.PETSc import ScalarType



def FEA_2d_heat(x_l, x_u, y_l, y_u, Element_size, yhat, vhat, wlam, alpha):
    x_length = x_u - x_l
    y_length = y_u - y_l
    Num_elem_x = int(x_length/Element_size)
    Num_elem_y = int(y_length/Element_size)
    el_deltax = x_length / (Num_elem_x)
    el_deltay = y_length / (Num_elem_y)

    Domain_mesh = mesh.create_rectangle(comm=MPI.COMM_WORLD, points=((x_l,y_l), (x_u,y_u)), n=(Num_elem_x, Num_elem_y),
                                        cell_type=mesh.CellType.quadrilateral,)
    V = fem.FunctionSpace(Domain_mesh, ('Lagrange', 1))

    Boundary_elements_x = mesh.locate_entities_boundary(Domain_mesh, dim=1, marker=lambda x: np.logical_or(np.isclose(x[:][0], x_l), np.isclose(x[:][0], x_u)))
    Boundary_elements_y = mesh.locate_entities_boundary(Domain_mesh, dim=1, marker=lambda x: np.logical_or(np.isclose(x[:][1], y_l), np.isclose(x[:][1], y_u)))
    facets = np.unique(np.append(Boundary_elements_x, Boundary_elements_y))
    dofs = fem.locate_dofs_topological(V=V, entity_dim=1, entities=facets)
    bc = fem.dirichletbc(value=ScalarType(700), dofs=dofs, V=V)
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)

    fkls = np.zeros((Num_elem_x+1) * (Num_elem_y+1))
    for n in range(0, np.size(yhat)):
        fkls += np.sqrt(wlam[n]) * vhat[:, n] * yhat[n]

    def my_expression(x):
        ix = np.abs(np.round(x[0]/el_deltax,2)).astype(int)
        iy = np.abs(np.round(x[1]/el_deltay,2)).astype(int)
        iz = (Num_elem_x+1) * ix + iy
        # Note: the return line should match Generate_source_data.py
        return alpha * fkls[iz] ** 6 + alpha * 2 * fkls[iz] ** 4 + alpha * 3 * fkls[iz] ** 2

    Q = fem.Function(V)
    Q.interpolate(my_expression)

    k = 100
    a = inner(k*grad(u), grad(v)) * dx
    L = inner(Q, u) * dx

    problem = fem.petsc.LinearProblem(a, L, bcs=[bc], petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    uh = problem.solve()

    Temp_field = uh.x.array.real
    Solution = np.zeros([(Num_elem_x + 1), (Num_elem_y + 1)])
    for n in range((Num_elem_x + 1) * (Num_elem_y + 1)):
        x = int(np.round(Domain_mesh.geometry.x[n, 0] / Element_size))
        y = int(np.round(Domain_mesh.geometry.x[n, 1] / Element_size))
        Solution[x, y] = Temp_field[n]
    Solution = np.reshape(Solution, [(Num_elem_x + 1)*(Num_elem_y + 1), 1]).T

    return Solution

