# Ψ0 no Prometheus

- `base/`: como baixar o Ψ0 base e rodá-lo em malha fechada no MuJoCo (servidor + cliente).
- `task3/`: o checkpoint real da Task 3 do paper ("Pick bottle, turn and pour into cup") avaliado em replay sobre os episódios gravados deles.
- `cena/`: cena do café para o MuJoCo, G1 + Dex3 e objetos nas medidas reais do laboratório (caneca 90 x Ø80, jarra 232 de altura, base Ø160, suporte do coador Ø80 x 205, pote Ø110 x 60, tampa Ø110 x 35, colher 120), autocontida (caminhos relativos em `cena/assets`).

Para rodar o simulador e os experimentos do zero, em ordem, veja [docs/GUIA_SIMULADOR_E_EXPERIMENTOS.md](../docs/GUIA_SIMULADOR_E_EXPERIMENTOS.md).
