"""
RCDM-SR Training Script
Train RCDM with Encoder for Super-Resolution
Architecture: LR → Encoder → ψ, x₀ = HR - ψ, HR = x₀ + ψ
"""

import torch
import argparse
import logging
import os
import numpy as np
from tensorboardX import SummaryWriter

import core.logger as Logger
import core.metrics as Metrics

import warnings
warnings.filterwarnings("ignore")


def create_dataset_single(dataset_opt, phase):
    """Create single LR-HR dataset"""
    from data.LRHR_ICPR_single import ICPRDatasetSingle
    return ICPRDatasetSingle(dataset_opt, phase)


def create_dataloader(dataset, dataset_opt, phase):
    """Create dataloader"""
    if phase == 'train':
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=dataset_opt['batch_size'],
            shuffle=dataset_opt.get('use_shuffle', True),
            num_workers=dataset_opt.get('num_workers', 4),
            pin_memory=True)
    elif phase == 'val':
        return torch.utils.data.DataLoader(
            dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)


def create_model_sr(opt):
    """Create RCDM-SR model"""
    from model.model_sr import DDPM_SR
    return DDPM_SR(opt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, default='config/RCDM-SR.json',
                        help='JSON file for configuration')
    parser.add_argument('-p', '--phase', type=str, choices=['train', 'val'],
                        help='Run either train(training) or val(generation)', default='train')
    parser.add_argument('-gpu', '--gpu_ids', type=str, default=None)
    parser.add_argument('-debug', '-d', action='store_true')
    
    print('='*60)
    print('RCDM-SR Training - With Encoder Module')
    print('Architecture: LR → Encoder → ψ → RCDM → HR')
    print('='*60)
    
    best_loss = float('inf')
    best_psnr = float('-inf')
    
    # Parse configs
    args = parser.parse_args()
    opt = Logger.parse(args)
    opt = Logger.dict_to_nonedict(opt)
    
    # Logging
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    Logger.setup_logger(None, opt['path']['log'],
                        'train', level=logging.INFO, screen=True)
    Logger.setup_logger('val', opt['path']['log'], 'val', level=logging.INFO)
    logger = logging.getLogger('base')
    logger.info(Logger.dict2str(opt))
    tb_logger = SummaryWriter(log_dir=opt['path']['tb_logger'])

    # Dataset
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train' and args.phase != 'val':
            train_set = create_dataset_single(dataset_opt, phase)
            train_loader = create_dataloader(train_set, dataset_opt, phase)
            logger.info(f'Train dataset: {len(train_set)} samples')
        elif phase == 'val':
            val_set = create_dataset_single(dataset_opt, phase)
            val_loader = create_dataloader(val_set, dataset_opt, phase)
            logger.info(f'Val dataset: {len(val_set)} samples')
    
    logger.info('Dataset Initialized')

    # Model
    diffusion = create_model_sr(opt)
    logger.info('RCDM-SR Model Initialized (With Encoder)')
    
    # Print model size
    total_params = sum(p.numel() for p in diffusion.netG.parameters())
    encoder_params = sum(p.numel() for p in diffusion.netG.encoder.parameters())
    unet_params = sum(p.numel() for p in diffusion.netG.denoise_fn.parameters())
    logger.info(f'Encoder parameters: {encoder_params:,}')
    logger.info(f'U-Net parameters: {unet_params:,}')
    logger.info(f'Total parameters: {total_params:,}')

    # Train
    current_step = diffusion.begin_step
    current_epoch = diffusion.begin_epoch
    n_iter = opt['train']['n_iter']

    if opt['path']['resume_state']:
        logger.info('Resuming training from epoch: {}, iter: {}.'.format(
            current_epoch, current_step))

    diffusion.set_new_noise_schedule(
        opt['model']['beta_schedule'][opt['phase']], schedule_phase=opt['phase'])
    
    if opt['phase'] == 'train':
        while current_step < n_iter:
            current_epoch += 1
            for _, train_data in enumerate(train_loader):
                current_step += 1
                if current_step > n_iter:
                    break
                
                diffusion.feed_data(train_data)
                diffusion.optimize_parameters()
                
                # Log
                if current_step % opt['train']['print_freq'] == 0:
                    logs = diffusion.get_current_log()
                    message = '<epoch:{:3d}, iter:{:8,d}> '.format(
                        current_epoch, current_step)
                    for k, v in logs.items():
                        message += '{:s}: {:.4e} '.format(k, v)
                        tb_logger.add_scalar(k, v, current_step)
                    logger.info(message)

                # Validation
                if current_step % opt['train']['val_freq'] == 0:
                    avg_psnr = 0.0
                    idx = 0
                    avg_val_loss = 0.0
                    result_path = '{}/{}'.format(opt['path']['results'], current_epoch)
                    os.makedirs(result_path, exist_ok=True)

                    diffusion.set_new_noise_schedule(
                        opt['model']['beta_schedule']['val'], schedule_phase='val')
                    
                    for _, val_data in enumerate(val_loader):
                        idx += 1
                        if idx > 10:  # Only validate on 10 samples for speed
                            break
                        
                        diffusion.feed_data(val_data)
                        loss = diffusion.test(continous=False)
                        visuals = diffusion.get_current_visuals()
                        
                        sr_img = Metrics.tensor2img(visuals['SR'])
                        hr_img = Metrics.tensor2img(visuals['HR'])
                        lr_img = Metrics.tensor2img(visuals['LR'])

                        # Save images
                        Metrics.save_img(
                            hr_img, '{}/{}_{}_hr.png'.format(result_path, current_step, idx))
                        Metrics.save_img(
                            sr_img, '{}/{}_{}_sr.png'.format(result_path, current_step, idx))
                        Metrics.save_img(
                            lr_img, '{}/{}_{}_lr.png'.format(result_path, current_step, idx))
                        
                        avg_psnr += Metrics.calculate_psnr(sr_img, hr_img)
                        avg_val_loss += loss.item()

                    avg_psnr = avg_psnr / idx
                    avg_val_loss = avg_val_loss / idx
                    
                    # Save best model
                    if avg_psnr > best_psnr:
                        best_psnr = avg_psnr
                        diffusion.save_network(current_epoch, current_step)
                        logger.info(f'New best PSNR: {best_psnr:.4f}')
                        
                    diffusion.set_new_noise_schedule(
                        opt['model']['beta_schedule']['train'], schedule_phase='train')
                    
                    logger.info('# Validation # PSNR: {:.4f}, Loss: {:.4e}'.format(
                        avg_psnr, avg_val_loss))
                    tb_logger.add_scalar('psnr', avg_psnr, current_step)

                # Save checkpoint
                if current_step % opt['train']['save_checkpoint_freq'] == 0:
                    logger.info('Saving models and training states.')
                    diffusion.save_network(current_epoch, current_step)

        logger.info('End of training.')
    
    else:
        # Validation mode
        logger.info('Begin Model Evaluation.')
        avg_psnr = 0.0
        avg_ssim = 0.0
        idx = 0
        result_path = '{}'.format(opt['path']['results'])
        os.makedirs(result_path, exist_ok=True)
        
        for _, val_data in enumerate(val_loader):
            idx += 1
            diffusion.feed_data(val_data)
            diffusion.test(continous=True)
            visuals = diffusion.get_current_visuals()
            
            hr_img = Metrics.tensor2img(visuals['HR'])
            lr_img = Metrics.tensor2img(visuals['LR'])
            
            if isinstance(visuals['SR'], list) or len(visuals['SR'].shape) == 4:
                sr_img = Metrics.tensor2img(visuals['SR'][-1])
            else:
                sr_img = Metrics.tensor2img(visuals['SR'])
            
            eval_psnr = Metrics.calculate_psnr(sr_img, hr_img)
            eval_ssim = Metrics.calculate_ssim(sr_img, hr_img)

            avg_psnr += eval_psnr
            avg_ssim += eval_ssim
            
            # Save
            Metrics.save_img(sr_img, '{}/{}_sr.png'.format(result_path, idx))
            Metrics.save_img(hr_img, '{}/{}_hr.png'.format(result_path, idx))
            Metrics.save_img(lr_img, '{}/{}_lr.png'.format(result_path, idx))

        avg_psnr = avg_psnr / idx
        avg_ssim = avg_ssim / idx

        logger.info('# Validation # PSNR: {:.4e}'.format(avg_psnr))
        logger.info('# Validation # SSIM: {:.4e}'.format(avg_ssim))
