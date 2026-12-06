"""Dévoileur — assistant de dévoilage de roue de vélo.

Le logiciel combine :

* trois capteurs de distance VL6180X (gauche / droite de la jante pour le
  voile, un radial pour le saut) lus sur le port série d'un Arduino Nano ;
* une webcam qui suit un marqueur ArUco collé sur un rayon pour connaître
  l'angle de la roue ;
* un algorithme qui cartographie le voile / saut sur un tour et calcule,
  rayon par rayon, les corrections à appliquer.

Cette version 0.1 est une **maquette** : tout tourne sur un banc simulé
(:mod:`devoileur.simulator`) pour valider l'ergonomie de l'interface.
"""

__version__ = "0.1.0"
