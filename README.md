# Dévoileur

Assistant de dévoilage de roue de vélo : trois capteurs VL6180X, une webcam
avec un marqueur ArUco et une interface graphique qui indique à l'opérateur,
**rayon par rayon**, quoi serrer ou desserrer.

> **Version 0.1 — maquette.** Toute l'interface fonctionne déjà, mais sur un
> **banc simulé** : roue voilée virtuelle, capteurs bruités, opérateur virtuel.
> La caméra est synthétique, mais elle affiche un vrai marqueur ArUco que
> OpenCV détecte réellement.

![Phase de correction](docs/maquette-correction.png)

## Installation

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Python 3.10 ou plus récent. Dépendances : PyQt5, NumPy, OpenCV (≥ 4.7 pour
l'API `ArucoDetector`) et pyserial.

## Lancement

```powershell
.venv\Scripts\python -m devoileur                     # démo complète, en boucle
.venv\Scripts\python -m devoileur --phase correction  # aller directement à une étape
.venv\Scripts\python -m devoileur --screenshot capture.png --delay 5
```

### Banc réel

```powershell
.venv\Scripts\python -m devoileur --reel                       # Arduino sur COM4, webcam 0
.venv\Scripts\python -m devoileur --reel --port COM5 --rayons 28 --rayon-repere droite
```

* **Capteurs** : firmware v3 du dépôt [devoileur-firmware](https://github.com/mgallissot/devoileur-firmware). Les trois VL6180X mesurent
  en parallèle (~80 à 100 Hz). Chaque ligne `t:<ms> g:<mm> d:<mm> s:<mm>`
  donne les distances brutes, datées par l'Arduino. Le PC recale cette heure
  sur la sienne, sans être gêné par les paquets USB, puis moyenne les mesures
  par angle. Le bouton D5 envoie `BOUTON`, qui valide l'étape en cours (par
  exemple « Fait » sur un rayon) sans toucher le clavier. L'ancien format
  lissé `saut:… voile:…` reste accepté, avec une compensation de son retard.
* **Marqueurs** : quatre marqueurs de 40 mm sur la roue et un sur le support
  des capteurs, à imprimer depuis
  [docs/marqueurs_aruco.pdf](docs/marqueurs_aruco.pdf), généré par
  `tools/generate_markers.py`.
  * L'ID 0 marque le rayon 01, qui sert d'origine.
  * Les ID 2, 3 et 4 se collent librement sur d'autres rayons, environ tous
    les 90°. Le logiciel apprend leur décalage quand ils sont vus en même
    temps que l'ID 0.
  * L'angle de la roue est la moyenne des marqueurs visibles qui
    s'accordent. Une fausse détection est donc écartée par vote.
  * Chaque marqueur est **calé sur son rayon**. Le bouton « Repères sur les
    rayons… » ouvre une fenêtre où l'on indique le numéro du rayon de chaque
    ID 2, 3, 4 (ou « auto » : le rayon le plus proche de la mesure). La
    fenêtre montre aussi le rayon vu par la caméra, le côté (bride) qui
    découle de l'alternance gauche/droite, et une alerte si le numéro
    indiqué ne correspond pas à la mesure. Les numéros sont mémorisés dans
    `~/.devoileur/banc.json`.
  * L'axe exact du rayon 01 est mesuré sur l'image : le profil le long de la
    jante, replié sur un espacement de rayon, montre où passent les rayons.
    Le marqueur n'est jamais collé pile sur l'axe du rayon ; l'écart est
    corrigé et affiché dans le journal.
  * L'ID 1 indique la position des capteurs. Dès qu'elle est stable
    (30 détections à moins de 0,6°), elle est **figée** et l'ID 1 n'est plus
    recherché. Elle est mémorisée dans `~/.devoileur/banc.json` avec le
    centre de la roue, et reprise telle quelle tant que la caméra n'a pas
    bougé.
  * Pour la faire réapprendre : cliquer le centre du moyeu sur l'image, ou
    supprimer ce fichier. `--capteurs-angle` l'impose.
* **Marqueurs masqués** : quand tous les marqueurs passent derrière le cadre,
  le support ou la main, l'angle est suivi **par les rayons**. Le logiciel
  compare, d'une image à l'autre, ce qui bouge sur un anneau proche de la
  jante : il corrèle des différences d'images, si bien que le décor fixe ne
  compte pas.
  * Roue arrêtée : rien n'est inventé, l'angle reste fixe.
  * La dérive est d'environ 2° en 5 s. Au retour d'un marqueur, l'écart
    constaté est réparti sur tout le passage masqué.
  * Les mesures capteurs prises pendant ce passage attendent cette
    correction, jusqu'à 3 s, avant d'entrer dans la cartographie.
  * Ce suivi dure au plus 6 s. Au-delà, le repère est déclaré perdu.
  * Le journal affiche les corrections de plus de 2°. Le statut caméra
    indique « suivi par les rayons ».
* **Calibration automatique** : la jante est trouvée par transformée de Hough
  et les capteurs sont placés grâce à l'ID 1. Un clic sur l'image corrige le
  centre du moyeu.
* **Nombre de rayons** : il est détecté pendant la rotation, ou imposé avec
  `--rayons`.
* `--rayon-repere gauche|droite` indique de quel côté (bride) part le rayon
  qui porte l'ID 0.

Dans la maquette, les étapes du fil d'Ariane (en haut) sont cliquables.
Dans la vue 3D : glisser pour tourner autour de la roue, molette pour zoomer,
double-clic pour revenir à la vue initiale.

## Modèle mécanique et filtrage

Le calcul des corrections repose sur un modèle physique de la roue
(`devoileur/mechanics.py`). La jante y est une poutre circulaire posée sur
une fondation élastique, et chaque rayon tendu agit comme un ressort.

* **Un tour d'écrou** raccourcit le rayon d'un pas de filetage (0,45 mm).
  La tension augmente d'environ 600 N. Le rayon tire alors la jante vers
  sa bride (voile) et vers le moyeu (saut).
* **Jante acier** (option `--jante`, acier par défaut) : 1 tour donne environ
  0,26 mm de voile et 0,16 mm de saut. L'effet latéral s'étale sur plusieurs
  rayons, avec un léger retour en sens inverse plus loin. L'effet radial est
  très local.
* **Solveur** : il corrige par **groupes de trois ou cinq rayons**, jamais
  un rayon isolé. Un groupe est centré sur le défaut et symétrique : deux
  rayons à même distance du centre reçoivent la même consigne. Trois rayons
  pour un défaut court, cinq pour un défaut large.
  * **Voile** : court +¼, −⅛, −⅛ ; large +⅛, −¼, +¼, −¼, +⅛ (ou l'inverse).
    La jante se déplace sur le côté sans créer de saut.
  * **Saut** : court +¼, +⅛, +⅛ ; large +⅛, +¼, +¼, +¼, +⅛. La jante
    descend vers le moyeu (ou remonte) sans créer de voile.
  * Au plus 12 rayons par tour, sans rayon commun entre groupes. Chaque ligne
    de la liste indique son groupe (« groupe 2/3 · voile 24→20 (5 rayons) · centre »).
  * Le voile et le saut sont pesés chacun par sa tolérance. La tension
    moyenne de chaque côté est préservée autant que possible.
* **Mode continu** (bouton du bandeau) : on serre / desserre **en faisant
  tourner la roue**. Le profil est remesuré en permanence : chaque case de 2°
  oublie ses anciens passages en ~3 s, donc l'effet d'un écrou apparaît en un
  ou deux tours. Après le premier tour complet, une **référence** est prise
  automatiquement (pointillés). « Nouvelle référence » ou le bouton du banc en
  reprend une. Le bandeau donne voile et saut avant → maintenant, le plus
  grand changement, et le changement au rayon qui passe sous les capteurs.
  Roue arrêtée, rien ne s'efface. En quittant le mode, une nouvelle
  cartographie est lancée.
* **Filtrage** : on ne garde de la mesure que les déformées que des
  tensions de rayons peuvent produire. Le reste est affiché à part : bruit,
  reflets, et soudure ou choc de la jante. Un défaut local signalé dans le
  journal ne se corrige pas avec les rayons. En plus, chaque case angulaire
  écarte les mesures aberrantes (filtre de Hampel).
* **Prudence, puis raideur mesurée** : à la 1re itération, seulement 70 %
  de la correction calculée est proposée. À chaque vérification, l'effet
  mesuré des corrections est comparé à l'effet prévu, et la raideur du
  modèle est ajustée à la roue réelle.
* **Côté du rayon 01** : c'est le côté du rayon qui porte l'ID 0. Il décide
  de toutes les consignes gauche/droite. Il se règle avec le bouton
  « Rayon 01 (ID 0) côté … ⇄ » ou `--rayon-repere`, et il est mémorisé.
  `--roue avant|arriere` donne la position des brides.
* **Arrêt anticipé** : toutes les demi-tours, les corrections sont
  recalculées. Si leur effet prévu ne bouge plus (à 15 % de la tolérance
  près) sur deux contrôles de suite, la cartographie s'arrête. Le bouton
  « Terminer maintenant » permet aussi de conclure à la main dès que toute
  la jante a été vue.
* **Largeur de jante** : gauche + droite est constant. Une mesure dont la
  somme s'écarte nettement est écartée (un capteur s'est trompé), et le
  capteur le plus bruité pèse moins dans le voile. Le journal donne le bruit
  de chaque capteur à la fin de chaque cartographie.

## Tensions des rayons (au son)

Bouton « Tensions (au son)… ». On amène un rayon sous les capteurs, roue
immobile, et on le pince entre la jante et le premier croisement. Le micro
(celui de la webcam par défaut) entend la note et l'attribue au rayon que
voit la caméra.

* À longueur égale, la tension est proportionnelle à f². Chaque rayon est
  donc comparé à la moyenne **de son côté**, sans tensiomètre (les deux
  côtés d'une roue arrière n'ont pas la même tension).
* Dès que la moitié des rayons est mesurée, le solveur cherche aussi à
  ramener les tensions dans ±15 % (`tension_tolerance`). Un rayon à sa
  tolérance de tension pèse autant qu'une jante à sa tolérance de voile.
  Si les deux objectifs se contredisent (jante elle-même déformée), le
  solveur fait un compromis.
* Après chaque correction, l'écart de tension est mis à jour par le modèle
  (ΔT par tour d'écrou / tension nominale `nominal_tension_n`), jusqu'à ce
  que le rayon soit pincé de nouveau.
* « Recalculer les corrections » refait le plan avec les tensions mesurées,
  sur la dernière cartographie.
* **Mesure guidée** : la fenêtre désigne le rayon à pincer (01, 02…). Un bip
  confirme chaque note, un carillon valide le rayon (deux notes à ±1 %), puis
  une voix annonce le suivant.
* **Bruit de l'atelier** : profil de bruit appris en continu, attaques jugées
  au-dessus de ce profil (150 Hz – 4 kHz), spectre blanchi (la raie de 120 Hz
  de l'atelier disparaît), note exigée stable sur toute la fenêtre.
* **Harmoniques** : un rayon est une tige raide, ses partiels sont un peu
  au-dessus de k·f0 (f_k = k·f0·√((1 + B·k²)/(1 + B)), B de quelques %). La
  note est retrouvée à partir de toute la série d'harmoniques, même si la
  fondamentale est faible. Plage de notes plausible déduite de la longueur des
  rayons (`spoke_length_mm`, 230 mm par défaut).
* **Affichage** : rayons colorés par tension dans la vue 3D (violet = mou,
  orange = tendu), couloir « Tension » sous le profil déroulé (prévu après
  corrections en pointillés), tension avant → après sur chaque correction.

## Déroulé d'un dévoilage

| # | Étape | Ce que fait l'opérateur | Ce que fait le logiciel |
|---|-------|-------------------------|-------------------------|
| 1 | Rotation | Fait tourner la roue, à la vitesse qui garde les repères détectés | Indique si les repères sont suivis, masqués ou perdus, compte les rayons sur un tour |
| 2 | Cartographie | Continue de tourner | Range chaque mesure par angle et continue tant que les valeurs ne sont pas sûres : incertitude du profil ≤ tolérance / 8 (≥ 3 tours, 20 au plus) |
| 3 | Correction | Amène chaque rayon désigné sous les capteurs et tourne l'écrou | Calcule les actions et suit leur avancement |
| 4 | Vérification | Refait tourner la roue | Refait la carte : si la roue est dans la tolérance, c'est fini, sinon nouvelle itération |

## Interface

* **Bandeau** : la consigne en cours en grand, la progression, le conseil de
  vitesse, et l'action principale.
* **Caméra** : l'image avec la détection ArUco, le centre du moyeu, la
  direction des capteurs et l'angle *repère → capteurs*.
* **Repère & vitesse** : un cadran schématique (capteurs fixes, marqueur qui
  tourne, écart signé, rayon actuellement sous les capteurs) et la jauge de
  vitesse avec sa zone conseillée.
* **Vue 3D** : la jante déformée (écarts exagérés ×20/×50/×100), colorée en
  bleu quand elle part à gauche et en ambre quand elle part à droite. Les
  rayons à corriger sont en vert (serrer) ou en rose (desserrer). Les capteurs
  sont fixes et la roue tourne avec l'angle mesuré.
* **Profil déroulé** : le voile et le saut sur 360° à partir du repère, avec
  la bande de tolérance, les zones pas encore mesurées (hachurées) et le
  profil prévu après corrections (pointillés).
* **Capteurs / État / Corrections / Journal** : les valeurs brutes, les écarts
  crête-à-crête, la couverture, l'itération, la liste des actions et
  l'historique.

## Principes de calcul

**Équilibrer, pas centrer.** Les capteurs ne sont pas centrés sur la jante.
Le voile se calcule par `(gauche − droite) / 2`, puis on retire la moyenne
sur le tour. Le modèle d'influence des rayons est lui aussi centré. On
corrige donc les *variations* le long de la jante, quel que soit l'offset des
capteurs. Un test vérifie que décaler les capteurs ne change pas le profil.

**Conventions** (voir `devoileur/model.py`) :

* Les angles sont en degrés, dans le sens trigonométrique vu de la caméra.
* Le rayon 01 porte le marqueur et sert d'origine (φ = 0) dans le repère roue.
* Un voile positif signifie que la jante part vers le capteur droit. Un saut
  positif signifie une bosse vers l'extérieur.
* Les rayons 01, 03, 05… sont côté gauche et les rayons 02, 04, 06… côté droit.

**Solveur** (`devoileur/solver.py`) : moindres carrés sur le voile et le saut,
avec pour inconnues les amplitudes de **groupes de trois ou cinq rayons** :
pour chaque rayon central, quatre gestes : voile court (+1, −½, −½), saut court
(+1, +½, +½), voile large (+½, −1, +1, −1, +½), saut large (+½, +1, +1, +1, +½). Les groupes sont choisis un à un (poursuite orthogonale) : à chaque fois,
celui qui réduit le plus le défaut restant, sans rayon commun avec les
précédents, puis tous les groupes retenus sont réajustés. On s'arrête à
**12 rayons** au plus. Le centre est arrondi au ¼ de tour, les autres rayons
tombent au ⅛. Ce qu'il reste est traité à l'itération suivante. Sur les roues simulées (dont le
modèle diffère volontairement de celui du solveur), la roue passe sous
0,5 mm de voile et 0,6 mm de saut en 2 à 5 itérations.

## Organisation du code

```
devoileur/
  __main__.py      point d'entrée et options de ligne de commande
  app.py           fenêtre principale et machine à états des étapes
  config.py        tolérances, vitesses, critères de cartographie
  model.py         géométrie de la roue, conventions, modèle d'influence
  mapping.py       cartographie angulaire multi-tours
  solver.py        calcul des corrections rayon par rayon
  audio.py         micro et détection de la note d'un rayon pincé
  tension.py       tensions relatives des rayons, suivies au fil des corrections
  simulator.py     banc virtuel (roue, capteurs, opérateur)
  vision.py        ArUco, calibration de l'image, caméra synthétique, webcam
  theme.py         palette, polices, feuille de style
  widgets/         composants dessinés avec QPainter (3D, cadran, graphiques…)
tests/             tests du cœur de calcul : python -m unittest
```

## Prochaines étapes

1. **Calibration caméra** : ajuster une ellipse sur la trajectoire de l'ID 0
   pour corriger une caméra placée de biais.
2. **Identification du modèle** : mesurer l'effet réel de chaque correction
   pour ajuster le gain en mm par tour de la roue en cours.
3. **Écran de réglages** : nombre de rayons, sens de croisement, tolérances.
