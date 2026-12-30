import torch


def feature_loss(fmap_r, fmap_g, branch_weights=None, branch_freq_weights=None):
    if branch_weights is None and branch_freq_weights is None:
        return 2 * sum(
            torch.mean(torch.abs(rl.detach().float() - gl.float()))
            for dr, dg in zip(fmap_r, fmap_g)
            for rl, gl in zip(dr, dg)
        )
    loss = 0
    for idx, (dr, dg) in enumerate(zip(fmap_r, fmap_g)):
        w = 1.0 if branch_weights is None else float(branch_weights[idx])
        if w == 0.0:
            continue
        fw = (
            branch_freq_weights[idx]
            if branch_freq_weights is not None and idx < len(branch_freq_weights)
            else None
        )
        fw_4d = fw.view(1, 1, -1, 1) if fw is not None else None
        branch_sum = 0
        for rl, gl in zip(dr, dg):
            diff = torch.abs(rl.detach().float() - gl.float())
            if fw_4d is not None and diff.ndim == 4 and diff.size(2) == fw_4d.size(2):
                branch_sum = branch_sum + torch.mean(diff * fw_4d)
            else:
                branch_sum = branch_sum + torch.mean(diff)
        loss = loss + (2.0 * w) * branch_sum
    return loss


def discriminator_loss(
    disc_real_outputs,
    disc_generated_outputs,
    *,
    return_details=True,
    branch_freq_weights=None,
):
    loss = 0
    r_losses = []
    g_losses = []
    for idx, (dr, dg) in enumerate(zip(disc_real_outputs, disc_generated_outputs)):
        fw = (
            branch_freq_weights[idx]
            if branch_freq_weights is not None and idx < len(branch_freq_weights)
            else None
        )
        dr_f = dr.float()
        dg_f = dg.float()
        if fw is not None and dr_f.ndim == 2 and dr_f.size(1) % fw.numel() == 0:
            n_bins = fw.numel()
            fw_3d = fw.view(1, n_bins, 1)
            r_loss = torch.mean(((1 - dr_f.view(dr_f.size(0), n_bins, -1)) ** 2) * fw_3d)
            g_loss = torch.mean((dg_f.view(dg_f.size(0), n_bins, -1) ** 2) * fw_3d)
        else:
            r_loss = torch.mean((1 - dr_f) ** 2)
            g_loss = torch.mean(dg_f ** 2)

        if return_details:
            r_losses.append(r_loss.item())
            g_losses.append(g_loss.item())
        loss += r_loss + g_loss

    return loss, r_losses, g_losses


def generator_loss(disc_outputs, branch_weights=None, branch_freq_weights=None):
    loss = 0
    gen_losses = []
    for idx, dg in enumerate(disc_outputs):
        w = 1.0 if branch_weights is None else float(branch_weights[idx])
        if w == 0.0:
            gen_losses.append(dg.new_zeros((), dtype=torch.float32))
            continue
        fw = (
            branch_freq_weights[idx]
            if branch_freq_weights is not None and idx < len(branch_freq_weights)
            else None
        )
        dg_f = dg.float()
        if fw is not None and dg_f.ndim == 2 and dg_f.size(1) % fw.numel() == 0:
            n_bins = fw.numel()
            fw_3d = fw.view(1, n_bins, 1)
            l = torch.mean(((1 - dg_f.view(dg_f.size(0), n_bins, -1)) ** 2) * fw_3d)
        else:
            l = torch.mean((1 - dg_f) ** 2)
        if w != 1.0:
            l = l * w
        gen_losses.append(l)
        loss += l

    return loss, gen_losses


def kl_loss(z_p, logs_q, m_p, logs_p, z_mask, frame_count=None):
    z_p, logs_q, m_p, logs_p, z_mask = (
        z_p.float(),
        logs_q.float(),
        m_p.float(),
        logs_p.float(),
        z_mask.float(),
    )
    kl = logs_p - logs_q - 0.5
    kl += 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    denom = z_mask.sum() if frame_count is None else frame_count
    return (kl * z_mask).sum() / denom
