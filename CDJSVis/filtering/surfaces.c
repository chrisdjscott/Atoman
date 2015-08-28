
/*******************************************************************************
 ** Surfaces module
 ** Copyright Chris Scott 2015
 *******************************************************************************/

#include <Python.h> // includes stdio.h, string.h, errno.h, stdlib.h
#include <numpy/arrayobject.h>
#include "array_utils.h"
#include "boxeslib.h"

#define DEBUG

/* function prototypes */
static PyObject* detectSurface(PyObject*, PyObject*);


/*******************************************************************************
 ** List of python methods available in this module
 *******************************************************************************/
static struct PyMethodDef methods[] = {
    {"detectSurface", detectSurface, METH_VARARGS, "Detect the surface and compute mean height and roughness"},
    {NULL, NULL, 0, NULL}
};


/*******************************************************************************
 ** Module initialisation function
 *******************************************************************************/
PyMODINIT_FUNC
initacna(void)
{
    (void)Py_InitModule("surfaces", methods);
    import_array();
}


/*******************************************************************************
 ** Detect the surface and compute mean height and roughness
 *******************************************************************************/
static PyObject*
detectSurface(PyObject *self, PyObject *args)
{
    int numAtoms, numBoxesEmpty;
    double approxColumnWidth, boxHeight;
    PyObject *pos=NULL;
    PyObject *cellDims=NULL;
    PyObject *pbc=NULL;
    PyObject *result=NULL;
    
    
    /* parse and check arguments from Python */
    if (PyArg_ParseTuple(args, "", &numAtoms, &PyArray_Type, &pos, &PyArray_Type, &cellDims, &PyArray_Type, &pbc,
            &approxColumnWidth, &boxHeight, &numBoxesEmpty))
    {
#ifdef DEBUG
        printf("SURFACESC: Detecting surface...\n");
        printf("SURFACESC: Num atoms %d\n", numAtoms);
        printf("SURFACESC: Approx column width %lf\n", approxColumnWidth);
#endif
        
        
        
        
        
        
        
        /* build result */
        result = Py_BuildValue("i", 0);
    }
    
    return result;
}
