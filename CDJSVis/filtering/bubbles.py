
"""
Code for finding bubbles within a lattice.

This uses a lot of the defects code and works in the following way:

* remove bubble species
* find vacancies
* add dummy atoms for vacancies
* compute Voronoi cells
* group vacancies into clusters -> same cluster if they are Voronoi neighbours
* put bubble species back in
  - if within a vacancies Voronoi volume then it is part of the "bubble"
  - take bubble vacancies out of the vacancy list
  - if not in a bubble then add to the list of interstitials
* option to show all vacancies or only bubbles, etc...
* option show ints too...
* option to draw outside of bubble as a mesh...?

"""




