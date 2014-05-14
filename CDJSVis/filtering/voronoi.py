
"""
Module for computing Voronoi tesselation

@author: Chris Scott

"""
import time
import logging
import multiprocessing as mp

import numpy as np
from scipy.spatial import Voronoi
import pyvoro


################################################################################

class VoronoiResult(object):
    """
    Object to hold Voronoi result
    
    """
    def __init__(self, voroList, pbc=None):
        self.voroList = voroList
        self.pbc = pbc
    
    def atomVolume(self, atomIndex):
        """
        Return Voronoi volume of given atom
        
        """
        return self.voroList[atomIndex]["volume"]
    
    def atomNumNebs(self, atomIndex):
        """
        Return number of neighbours (faces of Voronoi cell)
        
        """
        # check non neg???
        return len([v for v in self.voroList[atomIndex]["faces"] if v["adjacent_cell"] >= 0])
    
    def atomNebList(self, atomIndex):
        """
        Return list of neighbouring atom indexes
        
        """
        # what to do about negative??
        return [v["adjacent_cell"] for v in self.voroList[atomIndex]["faces"] if v["adjacent_cell"] >= 0]
    
    def getInputAtomPos(self, atomIndex):
        """
        Returns pos of atom that was used to calculate this Voro volume
        (eg. to check ordering is as expected)
        
        """
        return self.voroList[atomIndex]["original"]
    
    def atomVertices(self, atomIndex):
        """
        Return position of Voronoi vertices for given atoms Voronoi cell
        
        """
        return self.voroList[atomIndex]["vertices"]
    
    def atomFaces(self, atomIndex):
        """
        Return faces of Voronoi cell as list of list of indexes of vertices
        
        """
        negFound = False
        for v in self.voroList[atomIndex]["faces"]:
            if v["adjacent_cell"] < 0:
                negFound = True
                break
        
        if negFound:
            retval = None
        
        else:
            retval =  [v["vertices"] for v in self.voroList[atomIndex]["faces"]]
        
        return retval
        

################################################################################

def computeVoronoi(lattice, voronoiOptions, PBC):
    """
    Compute Voronoi
    
    """
#     computeVoronoiPyvoroParallel(lattice, voronoiOptions, PBC)
    
    return computeVoronoiPyvoro(lattice, voronoiOptions, PBC)

################################################################################

def _computeVoronoiWorker(rank, lattice, voronoiOptions, PBC, resultArray, resultQ):
    """
    Compute Voronoi worker
    
    """
    logger = logging.getLogger(__name__)
    
    # this is a hack to work with 8 procs, need a general way of doing this
    cellDims = lattice.cellDims
    halfDims = cellDims / 2.0
    minDims = np.zeros(3, np.float64)
    maxDims = np.zeros(3, np.float64)
    if rank == 0:
        maxDims = halfDims
    elif rank == 1:
        minDims[0] = halfDims[0]
        maxDims[:] = halfDims[:]
        maxDims[0] = cellDims[0]
    elif rank == 2:
        minDims[1] = halfDims[1]
        maxDims[:] = halfDims[:]
        maxDims[1] = cellDims[1]
    elif rank == 3:
        minDims[0] = halfDims[0]
        minDims[1] = halfDims[1]
        maxDims[:] = halfDims[:]
        maxDims[0] = cellDims[0]
        maxDims[1] = cellDims[1]
    elif rank == 4:
        minDims[2] = halfDims[2]
        maxDims[:] = halfDims[:]
        maxDims[2] = cellDims[2]
    elif rank == 5:
        minDims[0] = halfDims[0]
        minDims[2] = halfDims[2]
        maxDims[:] = halfDims[:]
        maxDims[2] = cellDims[2]
        maxDims[0] = cellDims[0]
    elif rank == 6:
        minDims[1] = halfDims[1]
        minDims[2] = halfDims[2]
        maxDims[:] = halfDims[:]
        maxDims[1] = cellDims[1]
        maxDims[2] = cellDims[2]
    elif rank == 7:
        minDims[0] = halfDims[0]
        minDims[1] = halfDims[1]
        minDims[2] = halfDims[2]
        maxDims[:] = cellDims[:]
    
    logger.debug("Rank %d: min (%f, %f, %f); max (%f, %f, %f)", rank, minDims[0], minDims[1], minDims[2], maxDims[0], maxDims[1], maxDims[2])
    
    # skin
    skin = voronoiOptions.dispersion
    skinMin = minDims - skin
    skinMax = maxDims + skin
    
    # apply PBCs
#     for i in xrange(3):
#         if PBC[i]:
#             if skinMin[i] < 0.0:
#                 skinMin[i] += cellDims[i]
#             if skinMax[i] > cellDims[i]:
#                 skinMax[i] -= cellDims[i]
    
    logger.debug("Rank %d: skin min (%f, %f, %f); skin max (%f, %f, %f)", rank, skinMin[0], skinMin[1], skinMin[2], skinMax[0], skinMax[1], skinMax[2])
    
    # array for storing local positions
    mainIndexes = np.empty(lattice.NAtoms, dtype=np.int32)
    skinIndexes = np.empty(lattice.NAtoms, dtype=np.int32)
    
    # build list of atom indexes (convert to C eventually)
    mainCount = 0
    skinCount = 0
    for i in xrange(lattice.NAtoms):
        pos = lattice.atomPos(i)
        
        isMain = True
        for j in xrange(3):
            if pos[j] > maxDims[j] or pos[j] < minDims[j]: # careful about multiple boxes owning atom!!!!
                isMain = False
        
        if isMain:
            mainIndexes[mainCount] = i
            mainCount += 1
        
        else:
            isSkin = True
            for j in xrange(3):
                # careful about multiple boxes owning atom!!!!
                if pos[j] <= skinMax[j] and pos[j] >= skinMin[j]:
                    pass
                
                elif PBC[j]:
                    if skinMin[j] < 0.0:
                        mintmp = skinMin[j] + cellDims[j]
                        maxtmp = skinMax[j] + cellDims[j]
                        if pos[j] <= maxtmp and pos[j] >= mintmp:
                            pass
                        
                        else:
                            isSkin = False
                    
                    elif skinMax[j] > 0.0:
                        mintmp = skinMin[j] - cellDims[j]
                        maxtmp = skinMax[j] - cellDims[j]
                        if pos[j] <= maxtmp and pos[j] >= mintmp:
                            pass
                        
                        else:
                            isSkin = False
                    
                    else:
                        isSkin = False
                
                else:
                    isSkin = False
            
            if isSkin:
                skinIndexes[skinCount] = i
                skinCount += 1
    
#     f = open("rank%d.dat" % rank, "w")
#     f.write("%d\n" % (mainCount + skinCount,))
#     f.write("%f %f %F\n" % tuple(cellDims))
#     for i in xrange(mainCount):
#         index = mainIndexes[i]
#         f.write("%s %f %f %f %f\n" % (lattice.atomSym(index), lattice.pos[3*index], lattice.pos[3*index+1], lattice.pos[3*index+2], lattice.charge[index]))
#     for i in xrange(skinCount):
#         index = skinIndexes[i]
#         f.write("%s %f %f %f %f\n" % (lattice.atomSym(index), lattice.pos[3*index], lattice.pos[3*index+1], lattice.pos[3*index+2], lattice.charge[index]))
#     f.close()
    
    logger.debug("Rank %d: %d main atoms; %d skin atoms (%d total)", rank, mainCount, skinCount, mainCount + skinCount)
    
    # resize
    mainIndexes.resize(mainCount)
    skinIndexes.resize(skinCount)
    
    # make points array
    pts = np.empty((mainCount + skinCount, 3), dtype=np.float64)
    
    count = 0
    for index in mainIndexes:
        pts[count][0] = lattice.pos[3*index]
        pts[count][1] = lattice.pos[3*index+1]
        pts[count][2] = lattice.pos[3*index+2]
        count += 1
    
    for index in skinIndexes:
        pts[count][0] = lattice.pos[3*index]
        pts[count][1] = lattice.pos[3*index+1]
        pts[count][2] = lattice.pos[3*index+2]
        count += 1
    
    # boundary
    upper = np.empty(3, np.float64)
    lower = np.empty(3, np.float64)
    for i in xrange(3):
        if PBC[i]:
            lower[i] = 0.0
            upper[i] = lattice.cellDims[i]
        
        else:
            lower[i] = lattice.minPos[i] - voronoiOptions.dispersion
            upper[i] = lattice.maxPos[i] + voronoiOptions.dispersion
    
    # radii
    if voronoiOptions.useRadii:
        radii = [lattice.specieCovalentRadius[specInd] for specInd in lattice.specie]
    
    else:
        radii = []
    
    # call pyvoro
    pyvoro_result = pyvoro.compute_voronoi(pts,
                                           [[lower[0], upper[0]], [lower[1], upper[1]], [lower[2], upper[2]]],
                                           voronoiOptions.dispersion,
                                           radii=radii,
                                           periodic=[bool(PBC[0]), bool(PBC[1]), bool(PBC[2])])
    
    resultQ.put((0, rank))
    

################################################################################

def computeVoronoiPyvoroParallel(lattice, voronoiOptions, PBC):
    """
    Compute Voronoi in parallel
    
    """
    logger = logging.getLogger(__name__)
    
    if (voronoiOptions.dispersion > lattice.cellDims[0] / 2.0 or voronoiOptions.dispersion > lattice.cellDims[1] / 2.0 or
            voronoiOptions.dispersion > lattice.cellDims[2] / 2.0):
        logger.error("Cannot do parallel voro with fixed num procs (=8) on system this small with dispersion that big")
        return
    
    vorotime = time.time()
    
    logger.info("Computing Voronoi (pyvoro parallel)")
    logger.debug("  NAtoms: %d", lattice.NAtoms)
    logger.info("  Dispersion is: %f", voronoiOptions.dispersion)
    logger.info("  PBCs are: %s %s %s", bool(PBC[0]), bool(PBC[1]), bool(PBC[2]))
    logger.info("  Using radii: %s", voronoiOptions.useRadii)
    
    # create shared array for results
    resultArray = mp.Array('d', lattice.NAtoms)
    
    # result q
    resultQ = mp.Queue()
    
    # create processes
    numProcs = 8
    workers = []
    for i in xrange(numProcs):
        p = mp.Process(target=_computeVoronoiWorker, args=(i, lattice, voronoiOptions, PBC, resultArray, resultQ))
        p.start()
        workers.append(p)
    
    statusDict = {}
    ok = True
    for i in xrange(numProcs):
        status, rank = resultQ.get()
        statusDict[rank] = status
        if status:
            ok = False
    
    for p in workers:
        p.join()
    
    if ok:
        logger.debug("All Voro workers exitted successfully")
    
    else:
        logger.error("Some Voro workers failed")
    
    vorotime = time.time() - vorotime
    logger.debug("  Compute Voronoi (parallel) time: %f", vorotime)
    
#     return vor

################################################################################

def computeVoronoiPyvoro(lattice, voronoiOptions, PBC):
    """
    Compute Voronoi
    
    """
    logger = logging.getLogger(__name__)
    
    vorotime = time.time()
    
    logger.info("Computing Voronoi (pyvoro)")
    logger.debug("  NAtoms: %d", lattice.NAtoms)
    logger.info("  Dispersion is: %f", voronoiOptions.dispersion)
    logger.info("  PBCs are: %s %s %s", bool(PBC[0]), bool(PBC[1]), bool(PBC[2]))
    logger.info("  Using radii: %s", voronoiOptions.useRadii)
    
    # make points
    ptsTime = time.time()
    pts = np.empty((lattice.NAtoms, 3), dtype=np.float64)
    for i in xrange(lattice.NAtoms):
        pts[i][0] = lattice.atomPos(i)[0]
        pts[i][1] = lattice.atomPos(i)[1]
        pts[i][2] = lattice.atomPos(i)[2]
    ptsTime = time.time() - ptsTime
    
    # boundary
    upper = np.empty(3, np.float64)
    lower = np.empty(3, np.float64)
    for i in xrange(3):
        if PBC[i]:
            lower[i] = 0.0
            upper[i] = lattice.cellDims[i]
        
        else:
            lower[i] = lattice.minPos[i] - voronoiOptions.dispersion
            upper[i] = lattice.maxPos[i] + voronoiOptions.dispersion
    
    logger.info("  Limits: [[%f, %f], [%f, %f], [%f, %f]]", lower[0], upper[0], lower[1], upper[1], lower[2], upper[2])
    
    # radii
    if voronoiOptions.useRadii:
        radii = [lattice.specieCovalentRadius[specInd] for specInd in lattice.specie]
    
    else:
        radii = []
    
    # call pyvoro
    pyvoro_result = pyvoro.compute_voronoi(pts,
                                           [[lower[0], upper[0]], [lower[1], upper[1]], [lower[2], upper[2]]],
                                           voronoiOptions.dispersion,
                                           radii=radii,
                                           periodic=[bool(PBC[0]), bool(PBC[1]), bool(PBC[2])])
    
    # create result object
    vor = VoronoiResult(pyvoro_result, PBC)
    
    # save to file
    if voronoiOptions.outputToFile:
        fn = voronoiOptions.outputFilename
        
        #TODO: make this a CLIB
        
        lines = []
        nl = lines.append
        
        nl("Atom index,Voronoi volume,Voronoi neighbours (faces)")
        
        for i in xrange(lattice.NAtoms):
            line = "%d,%f,%s" % (i, vor.atomVolume(i), vor.atomNumNebs(i))
            nl(line)
        
        nl("")
        
        logger.info("  Writing Voronoi data to file: %s", fn)
        
        f = open(fn, "w")
        f.write("\n".join(lines))
        f.close()
    
#     print "CHECKING NEBS"
#     for i in xrange(lattice.NAtoms):
#         nebs = vor.atomNebList(i)
#         for neb in nebs:
#             if neb < 0:
#                 print "******* neg neb for %d" % i
    
    vorotime = time.time() - vorotime
    logger.debug("  Compute Voronoi time: %f", vorotime)
    logger.debug("    pts time: %f", ptsTime)
    
    return vor

################################################################################

def computeVoronoiScipy(lattice, log=None):
    """
    Compute Voronoi
    
    """
    vorotime = time.time()
    print "COMPUTING VORONOI"
    print "NATOMS", lattice.NAtoms
     
    # make points
    pts = np.empty((lattice.NAtoms, 3), dtype=np.float64)
    for i in xrange(lattice.NAtoms):
        pts[i][0] = lattice.atomPos(i)[0]
        pts[i][1] = lattice.atomPos(i)[1]
        pts[i][2] = lattice.atomPos(i)[2]
    
    # compute
    vor = Voronoi(pts)
     
    print vor
     
    assert len(vor.point_region) == lattice.NAtoms
      
    # atom near middle (3768)
    index = 3768
    assert index < lattice.NAtoms
     
    assert vor.point_region[index] != -1
     
    # point_region is index of that atoms region (in regions array)
    print "REGION OF %d: %d" % (index, vor.point_region[index])
    regionIndex = vor.point_region[index]
     
    # each element of region array holds array of indexes of vertices that make this region
    region = vor.regions[regionIndex]
    print "REGION:", len(region), region
     
    ok = True
    for vertid in region:
        if vertid == -1:
            ok = False
            break
     
    if not ok:
        print "ERROR: UNBOUNDED REGION"
    else:
        pass
    
    vorotime = time.time() - vorotime
    print "SCIPY VORO TIME", vorotime
      
    log("SCIPY VORO TIME: %f" % vorotime)
    
    return vor
