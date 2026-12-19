import numpy as np
# the goal of this routine is to return the minimum cost dynamic programming
# solution given a set of unary and pairwise costs
def dynamicProgram(unaryCosts, pairwiseCosts):
    unaryCosts = np.asarray(unaryCosts)
    pairwiseCosts = np.asarray(pairwiseCosts)

    # count number of positions (i.e. pixels in the scanline), and nodes at each
    # position (i.e. the number of distinct possible disparities at each position)
    nNodesPerPosition = len(unaryCosts)
    nPosition = len(unaryCosts[0])

    # define minimum cost matrix - each element will eventually contain
    # the minimum cost to reach this node from the left hand side.
    # We will update it as we move from left to right
    minimumCost = np.zeros([nNodesPerPosition, nPosition])

    # define parent matrix - each element will contain the (vertical) index of
    # the node that preceded it on the path.  Since the first column has no
    # parents, we will leave it set to zeros.
    parents = np.zeros([nNodesPerPosition, nPosition], dtype=int)

    # FORWARD PASS
    # fill in first column of minimum cost matrix
    for cNode in range(nNodesPerPosition):
        minimumCost[cNode, 0] = unaryCosts[cNode, 0]

    # Now run through each position (column)
    for cPosition in range(1, nPosition):
        # run through each node (element of column)
        for cNode in range(nNodesPerPosition):
            # now we find the costs of all paths from the previous column to this node
            possPathCosts = np.zeros([nNodesPerPosition])
            for cPrevNode in range(nNodesPerPosition):
                # fill in elements of possPathCosts
                possPathCosts[cPrevNode] = unaryCosts[cNode, cPosition] + pairwiseCosts[cPrevNode, cNode] + minimumCost[cPrevNode, cPosition - 1]

            # find the minimum of the possible paths 
            minCost = np.min(possPathCosts)
            ind = np.argmin(possPathCosts)
            
            # Assertion to check that there is only one minimum cost.

            # store the minimum cost in the minimumCost matrix
            minimumCost[cNode,cPosition] = minCost
            
            # store the parent index in the parents matrix
            parents[cNode,cPosition] = ind

    #BACKWARD PASS
    # we will now fill in the bestPath vector
    bestPath = np.zeros([nPosition,1])
    
    # find the index of the overall minimum cost from the last column and put this
    # into the last entry of best path
    minInd = np.argmin(minimumCost[:, -1])
    bestPath[-1] = minInd

    # parent of the node just found: the disparity at the previous pixel
    bestParent = parents[minInd, -1]

    # run backwards through the cost matrix tracing the best path
    for cPosition in range(nPosition - 2, -1, -1):
        bestPath[cPosition] = bestParent
        bestParent = parents[bestParent, cPosition]
    return bestPath

def dynamicProgramVec(unaryCosts, pairwiseCosts):
    unaryCosts = np.asarray(unaryCosts)
    pairwiseCosts = np.asarray(pairwiseCosts)

    # count number of positions (i.e. pixels in the scanline), and nodes at each
    # position (i.e. the number of distinct possible disparities at each position)
    nNodesPerPosition = len(unaryCosts)
    nPosition = len(unaryCosts[0])

    parents = np.zeros([nNodesPerPosition, nPosition], dtype=int)

    previousCosts = np.zeros(nNodesPerPosition)
    previousCosts[:] = unaryCosts[:, 0]

    for cPosition in range(1, nPosition):
        pathCosts = pairwiseCosts + previousCosts[:, None]
        pathCosts += unaryCosts[:, cPosition][None, :]
        parents[:, cPosition] = np.argmin(pathCosts, axis=0)
        previousCosts = np.min(pathCosts, axis=0)

    bestPath = np.zeros([nPosition, 1])
    bestPath[-1, 0] = np.argmin(previousCosts)
    for cPosition in range(nPosition - 1, 0, -1):
        bestPath[cPosition - 1, 0] = parents[int(bestPath[cPosition, 0]), cPosition]
    return bestPath