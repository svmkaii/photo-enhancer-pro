# Photo Enhancer Pro

Outil local de restauration et d’agrandissement de photos. Il traite une image ou un lot, propose une comparaison avant/après et exporte en JPG ou PNG.

## Fonctionnement

L’interface web envoie les images à un serveur FastAPI sur la même machine. Real-ESRGAN agrandit l’image et GFPGAN restaure les visages quand l’option est activée. Selon la configuration, le calcul peut utiliser le CPU, CUDA, MPS ou Vulkan. Les modèles se chargent à la demande. Les images sont traitées localement.

## Démarrage

Installer Python 3.11 ou 3.12. Sous Windows, exécuter `setup.bat`, puis `start.bat`. Sous macOS ou Linux, exécuter `bash setup.sh`, puis `bash start.sh`. Le premier démarrage ou traitement peut nécessiter un téléchargement de dépendances et de modèles.

`backend/` contient l’API et le pipeline. `frontend/` contient l’interface. `launcher/` et `build_launcher.bat` permettent de reconstruire le lanceur Windows. Les composants et modèles tiers conservent leurs licences respectives.


La [colorisation](https://github.com/richzhang/colorization) utilise les composants de Richard Zhang et de ses coauteurs. Leur [licence BSD-2-Clause](backend/colorizers/LICENSE) accompagne les sources.
