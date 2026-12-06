

import torchattacks
def cw_attack(model, images, labels, criterion,
              c=1, kappa=0, steps=50, lr=0.01):

    attack = torchattacks.CW(
        model,
        c=c,
        kappa=kappa,
        steps=steps,
        lr=lr
    )

    return attack(images, labels).detach()
