"""Source-data physics tasks, with independent checks and explicit setup gates.

P12/P14 are fully specified mathematical simulation benchmarks. Other families
consume a checksum-pinned source-data pack; they never fall back to toy data.
The dataset schemas and adaptations are documented in PHYSICS_EXPANSION.md.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy.linalg import expm
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.stats import wasserstein_distance

from .runtime import CandidateError, require


def data_directory(proposal):
    root = os.environ.get('AUTORESEARCH_PHYSICS_DATA')
    if root:
        return Path(root) / proposal
    return Path(__file__).resolve().parents[1] / 'data' / 'physics-expansion' / proposal


def array(value, shape=None, name='output', *, complex_ok=False):
    result = np.asarray(value)
    require(result.dtype.kind in ('iufc' if complex_ok else 'iuf'), f'{name} must be numeric')
    require(np.all(np.isfinite(result)), f'{name} must be finite')
    if shape is not None:
        require(result.shape == tuple(shape), f'{name} must have shape {tuple(shape)}; got {result.shape}')
    return result


def load_pack(proposal, directory=None):
    directory = Path(directory) if directory else data_directory(proposal)
    manifest_path = directory / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'{proposal}: source-data pack missing at {directory}. Run scripts/prepare_physics_expansion.py; no synthetic fallback is allowed.')
    manifest = json.loads(manifest_path.read_text())
    require(manifest.get('proposal_id') == proposal, 'source pack belongs to another proposal')
    require(manifest.get('fixture_only') is False, 'fixtures cannot serve as benchmark data')
    require(manifest.get('source_kind') in {'experimental', 'source_simulation', 'source_model'}, 'source kind must be explicit')
    require(isinstance(manifest.get('sources'), list) and len(manifest['sources']) > 0, 'source provenance is missing')
    path = directory / 'benchmark.npz'
    require(path.is_file(), 'source data file is missing')
    require(hashlib.sha256(path.read_bytes()).hexdigest() == manifest.get('sha256'), 'source pack checksum mismatch')
    with np.load(path, allow_pickle=False) as opened:
        data = {key: opened[key] for key in opened.files}
    return data, manifest


def disjoint(train, test, label='groups'):
    require(len(set(np.asarray(train).tolist()) & set(np.asarray(test).tolist())) == 0,
            f'training and evaluation {label} overlap')


def shear_bias(prediction, truth):
    truth = array(truth, name='true shear')
    prediction = array(prediction, truth.shape, 'estimated shear')
    require(truth.ndim == 2 and truth.shape[1] == 2 and len(truth) >= 6, 'at least six two-component subfields required')
    values = []
    for component in range(2):
        x = np.column_stack((truth[:, component], np.ones(len(truth))))
        require(np.linalg.matrix_rank(x) == 2, 'shear calibration requires distinct true shears')
        slope, additive = np.linalg.lstsq(x, prediction[:, component], rcond=None)[0]
        values.append((float(slope - 1), float(additive)))
    # GREAT3 constant-shear ground branch targets; report biases explicitly.
    m = np.asarray([v[0] for v in values]); c = np.asarray([v[1] for v in values])
    loss = float(np.sum((m / .002)**2 + (c / .0002)**2))
    return 2000 * 1.232 / math.sqrt(4 + loss), {'multiplicative_bias': m.tolist(), 'additive_bias': c.tolist(),
        'metric': 'GREAT3_constant_ground_Qc', 'sigma_min_squared': 4.0, 'adaptation': 'constant ground branch; no variable-shear metric'}


def weak_lensing(candidate, data, metadata):
    images = array(data['images'], name='galaxy images')
    psf = array(data['psf'], name='PSF images')
    require(images.ndim == 4 and len(psf) == len(images), 'images must be subfield, galaxy, y, x and have matching PSFs')
    disjoint(data['development_group_ids'], data['group_ids'], 'noise-cancellation groups')
    output = []
    for i, group in enumerate(data['group_ids']):
        estimate = candidate.estimate_shear(images[i].copy(), psf[i].copy(), {'group_id': str(group),
            'pixel_scale_arcsec': metadata['pixel_scale_arcsec']})
        output.append(array(estimate, (2,), 'subfield shear'))
    angle = array(data['psf_rotation_radians'], (len(output),), 'PSF rotation')
    rotation = np.exp(-2j*angle)
    def rotate(values):
        values=np.asarray(values); z=(values[:,0]+1j*values[:,1])*rotation
        return np.column_stack([z.real,z.imag])
    return shear_bias(rotate(output), rotate(data['true_shear']))


def detection_metrics(background, foreground, injection_times, weights, *, background_seconds, max_far, tolerance):
    """Unique injection association and an independent finite-background FAR cut."""
    background = array(background, name='background detections')
    foreground = array(foreground, name='foreground detections')
    for events in (background, foreground):
        require(events.ndim == 2 and events.shape[1] == 2, 'detections must be (time_seconds, ranking_statistic) rows')
    require(background_seconds * max_far >= 10, 'background is too short: at least 10 expected false alarms at the declared FAR are needed')
    allowed = int(math.floor(max_far * background_seconds))
    ranks = np.sort(background[:, 1])
    threshold = float(ranks[-allowed-1]) if len(ranks) > allowed else -np.inf
    injections = array(injection_times, name='injection times')
    weights = array(weights, injections.shape, 'injection volume weights')
    require(np.all(weights >= 0) and weights.sum() > 0, 'invalid volume weights')
    found = np.zeros(len(injections), dtype=bool)
    for event in foreground[np.argsort(-foreground[:, 1])]:
        if event[1] <= threshold:
            continue
        separation = np.abs(injections - event[0])
        eligible = np.flatnonzero((separation <= tolerance) & ~found)
        if len(eligible):
            found[eligible[np.argmin(separation[eligible])]] = True
    volume = float(weights[found].sum())
    distance = (3 * volume / (4 * np.pi)) ** (1/3)
    return distance, {'sensitive_volume_mpc3': volume, 'recovered_injections': int(found.sum()),
        'injections': len(injections), 'false_alarms': int(np.sum(background[:, 1] > threshold)),
        'background_seconds': float(background_seconds), 'far_resolution_hz': 1/background_seconds,
        'false_alarm_rate_hz': float(np.sum(background[:, 1] > threshold)/background_seconds),
        'ranking_threshold': threshold if np.isfinite(threshold) else None, 'metric': 'sensitive_distance_at_declared_FAR'}


def gravitational_waves(candidate, data, metadata):
    disjoint(data['development_block_ids'], data['test_block_ids'], 'observing-time blocks')
    outputs = []
    for mode in ('background', 'foreground'):
        strain = array(data[mode], name=f'{mode} strain')
        require(strain.ndim == 2 and strain.shape[0] == 2, 'two detector strain channels required')
        output = candidate.search(strain[0].copy(), strain[1].copy(), {
            'sample_rate_hz': metadata['sample_rate_hz'], 'epoch': metadata[mode + '_epoch']})
        events = array(output, name='detections')
        require(events.ndim == 2 and events.shape[1] == 2, 'search returns (time, rank) pairs')
        require(np.all((events[:,0] >= metadata[mode+'_epoch']) &
                       (events[:,0] < metadata[mode+'_epoch'] + strain.shape[1]/metadata['sample_rate_hz'])), 'event time outside supplied block')
        # Collapse multiple triggers from a single local event before counting FAR.
        kept = []
        for index in np.argsort(-events[:,1]):
            if all(abs(events[index,0]-events[j,0]) > metadata['cluster_seconds'] for j in kept):
                kept.append(int(index))
        outputs.append(events[kept] if kept else np.empty((0,2)))
    return detection_metrics(*outputs, data['injection_times'], data['injection_volume_weights'],
        background_seconds=data['background'].shape[1]/metadata['sample_rate_hz'], max_far=metadata['max_far_hz'], tolerance=metadata['match_seconds'])


def decoding_metrics(predicted, truth):
    truth = np.asarray(truth)
    if truth.dtype.kind=='b':truth=truth.astype(np.uint8)
    predicted=np.asarray(predicted)
    if predicted.dtype.kind=='b':predicted=predicted.astype(np.uint8)
    truth = array(truth, name='logical observables')
    require(np.all((truth==0)|(truth==1)), 'logical truth must contain bits')
    predicted = array(predicted, truth.shape, 'logical corrections')
    require(truth.ndim == 2 and len(truth) > 0, 'logical observables require shot and observable axes')
    require(np.all((predicted == 0)|(predicted == 1)), 'logical corrections must be bits')
    failures = np.any(predicted != truth, axis=1)
    n, k = len(failures), int(failures.sum())
    z = 1.959963984540054
    center = (k/n + z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt((k/n)*(1-k/n)/n+z*z/(4*n*n))/(1+z*z/n)
    return k/n, {'logical_failures': k, 'shots': n, 'wilson_95': [center-half,center+half], 'metric': 'logical_failure_per_complete_shot'}


def surface_code(candidate, data, metadata):
    if 'cases' in metadata:
        scores=[]; records=[]
        for i,case in enumerate(metadata['cases']):
            subset={'train_batch_ids':data['train_batch_ids'],'test_batch_ids':[case['batch_id']],
                'detectors':data[f'detectors_{i}'],'logical_truth':data[f'logical_truth_{i}']}
            score,detail=surface_code(candidate,subset,case);scores.append(score)
            records.append(dict(detail,code_distance=case['code_distance'],batch_id=case['batch_id']))
        return float(np.mean(scores)),{'metric':'macro_acquisition_logical_failure_rate','acquisitions':records,
            'shots':sum(r['shots'] for r in records),'source':'complete released experimental shot batches; no synthetic shots'}
    disjoint(data['train_batch_ids'], data['test_batch_ids'], 'acquisition batches')
    syndrome = array(data['detectors'], name='detector events')
    require(np.all((syndrome == 0)|(syndrome == 1)), 'detector events must be bits')
    start = time.perf_counter()
    prediction = candidate.decode(syndrome.copy(), {'detector_error_model': metadata['detector_error_model'],
        'num_observables': data['logical_truth'].shape[1], 'code_distance': metadata['code_distance']})
    value, details = decoding_metrics(prediction, data['logical_truth'])
    details['decode_seconds'] = time.perf_counter()-start
    return value, details


def shower_features(showers, energy, geometry):
    showers = array(showers, name='showers')
    energy = array(energy, (len(showers),), 'incident energy')
    require(np.all(showers >= 0) and np.all(energy > 0), 'energy deposits must be nonnegative; incident energies positive')
    require(showers.ndim == 2 and len(geometry['layer']) == showers.shape[1], 'voxel geometry does not match showers')
    layer = np.asarray(geometry['layer']); x = np.asarray(geometry['x']); y = np.asarray(geometry['y'])
    values = [showers.sum(axis=1)/energy, (showers == 0).mean(axis=1)]
    for level in np.unique(layer):
        mask = layer == level
        weight = showers[:,mask]; deposited = weight.sum(axis=1); safe = np.maximum(deposited, 1e-12)
        mx = weight @ x[mask]/safe; my = weight @ y[mask]/safe
        values.extend([deposited/energy, mx, my, np.sqrt(np.maximum(0,weight @ (x[mask]**2)/safe-mx**2)),
                       np.sqrt(np.maximum(0,weight @ (y[mask]**2)/safe-my**2))])
    return np.column_stack(values)


def calorimeter(candidate, data, metadata):
    disjoint(data['train_event_ids'], data['test_event_ids'], 'shower events')
    training = {'showers':data['train_showers'].copy(), 'incident_energies':data['train_energy'].copy(), 'geometry':copy.deepcopy(metadata['geometry'])}
    sampler = candidate.fit_showers(training)
    require(callable(sampler), 'fit_showers must return a callable sampler(incident_energies, rng)')
    start = time.perf_counter()
    generated = array(sampler(data['test_energy'].copy(),np.random.default_rng(14191)),data['test_showers'].shape,'generated showers')
    seconds = time.perf_counter()-start
    reference = shower_features(data['test_showers'],data['test_energy'],metadata['geometry'])
    proposed = shower_features(generated,data['test_energy'],metadata['geometry'])
    losses = []
    for energy in np.unique(data['test_energy']):
        a = reference[data['test_energy']==energy]; b = proposed[data['test_energy']==energy]
        require(len(a) >= 16, 'at least 16 reference showers per energy required')
        scales = np.maximum(np.std(a,axis=0),1e-6)
        losses.append(float(np.mean([wasserstein_distance(a[:,j],b[:,j])/scales[j] for j in range(a.shape[1])])))
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(8191); order = rng.permutation(len(reference)); split = len(order)//2
    train,test = order[:split],order[split:]
    classifier = make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,C=.2,random_state=8191))
    classifier.fit(np.concatenate([reference[train],proposed[train]]),np.r_[np.zeros(len(train)),np.ones(len(train))])
    discrimination = roc_auc_score(np.r_[np.zeros(len(test)),np.ones(len(test))],
        classifier.predict_proba(np.concatenate([reference[test],proposed[test]]))[:,1])
    return float(np.mean(losses)), {'metric':'mean_per_energy_standardized_feature_Wasserstein',
        'classifier_auc_diagnostic':float(discrimination), 'sampling_seconds':seconds, 'showers':len(generated),
        'adaptation':'CPU source-data subset; independent HLF-inspired metric, not the full CaloChallenge leaderboard'}


def trackml_score(particle, weights, labels):
    """TrackML's strict two-sided majority rule, independently implemented."""
    particle = np.asarray(particle,dtype=np.int64)
    weights = array(weights,particle.shape,'truth weights')
    labels = array(labels,particle.shape,'track IDs')
    require(np.all(labels == np.floor(labels)) and np.all(labels >= 0) and np.all(labels < 2**53), 'track IDs must be nonnegative safe integers')
    require(np.all(weights >= 0) and abs(weights.sum()-1) < 1e-5, 'event truth weights must sum to one')
    _,part_idx,part_counts = np.unique(particle,return_inverse=True,return_counts=True)
    _,track_idx,track_counts = np.unique(labels.astype(np.int64),return_inverse=True,return_counts=True)
    pairs,inverse,pair_counts = np.unique(np.column_stack([part_idx,track_idx]),axis=0,return_inverse=True,return_counts=True)
    good = (2*pair_counts > part_counts[pairs[:,0]]) & (2*pair_counts > track_counts[pairs[:,1]])
    accepted = good[inverse] & (particle != 0)
    return float(weights[accepted].sum())


def tracking(candidate,data,metadata):
    disjoint(data['development_event_ids'],data['event_ids'],'TrackML events')
    scores = []
    for i,event_id in enumerate(data['event_ids']):
        hits = data[f'hits_{i}']; cells=data[f'cells_{i}']
        labels = candidate.assign_tracks(hits.copy(),cells.copy(),{'detector':data['detector'].copy(),'event_id':int(event_id),
            'hit_columns':['hit_id','x','y','z','volume_id','layer_id','module_id'],'cell_columns':['hit_id','ch0','ch1','value']})
        scores.append(trackml_score(data[f'particle_{i}'],data[f'weights_{i}'],labels))
    return float(np.mean(scores)),{'metric':'mean_official_weighted_majority_match','events':len(scores),'event_scores':scores}


def collider_metrics(truth,scores,mass):
    from sklearn.metrics import roc_auc_score
    truth = array(truth,name='truth'); scores=array(scores,truth.shape,'anomaly scores'); mass=array(mass,truth.shape,'dijet mass')
    require(np.all((truth==0)|(truth==1)) and len(np.unique(truth))==2,'both signal and background needed')
    bg=scores[truth==0]; sig=scores[truth==1]
    allowed=math.floor(.05*len(bg)); require(allowed>=1,'too few background events')
    threshold=np.sort(bg)[-allowed-1]; selected=bg>threshold
    fpr=float(selected.mean()); tpr=float(np.mean(sig>threshold))
    edges=np.quantile(mass[truth==0],np.linspace(0,1,11)); edges=np.unique(edges)
    all_hist,_=np.histogram(mass[truth==0],edges); pass_hist,_=np.histogram(mass[truth==0][selected],edges)
    expected=all_hist*fpr; sculpt=float(np.sum((pass_hist-expected)**2/(expected+1))/(max(1,len(edges)-2)))
    sic=tpr/math.sqrt(max(fpr,1/len(bg)))
    return sic/(1+sculpt),{'metric':'SIC_at_5percent_background_divided_by_1_plus_mass_sculpting',
        'signal_efficiency':tpr,'background_efficiency':fpr,'sic':sic,'mass_sculpting_chi2_per_bin':sculpt,
        'auc':float(roc_auc_score(truth,scores)),'discovery_claim':False}


def collider(candidate,data,metadata):
    disjoint(data['train_event_ids'],data['test_event_ids'],'collider events')
    disjoint(data['null_event_ids'],data['test_event_ids'],'null/test collider events')
    disjoint(data['null_event_ids'],data['train_event_ids'],'null/training collider events')
    ranker=candidate.fit(data['control_features'].copy())
    require(hasattr(ranker,'score'),'fit must return an object exposing score(events)')
    scores=ranker.score(data['test_features'].copy())
    value,details=collider_metrics(data['truth'],scores,data['mass'])
    null=array(ranker.score(data['null_features'].copy()),(len(data['null_features']),),'no-signal scores')
    # Null behavior is a distribution-shift diagnostic, never a discovery p value.
    bg=np.asarray(scores)[data['truth']==0]; threshold=np.quantile(bg,.95)
    details['null_acceptance_at_test_threshold']=float(np.mean(null>threshold))
    return value,details


def crps(samples, truth):
    """Proper scalar posterior score, O(n log n), no pairwise allocation."""
    x = np.sort(array(samples, name='posterior samples'))
    require(x.ndim == 1 and len(x) >= 16, 'at least 16 posterior samples required')
    n = len(x)
    return float(np.mean(np.abs(x-truth)) - np.sum((2*np.arange(n)-n+1)*x)/(n*n))


def lens_forward(parameters, config):
    """Independent lenstronomy imaging/Fermat and dynamical forward likelihood."""
    from copy import deepcopy
    from astropy.cosmology import FlatLambdaCDM
    from lenstronomy.Data.imaging_data import ImageData
    from lenstronomy.Data.psf import PSF
    from lenstronomy.LensModel.lens_model import LensModel
    from lenstronomy.LightModel.light_model import LightModel
    from lenstronomy.PointSource.point_source import PointSource
    from lenstronomy.ImSim.image_model import ImageModel
    from lenstronomy.Analysis.kinematics_api import KinematicsAPI
    kwargs = deepcopy(config['model_parameters'])
    for value, binding in zip(parameters[1:], config['bindings']):
        group, index, key = binding
        kwargs[group][index][key] = float(value)
    cosmology = FlatLambdaCDM(H0=70, Om0=.27)
    zd,zs = config['z_lens'],config['z_source']
    dd = cosmology.angular_diameter_distance(zd).value
    ds = cosmology.angular_diameter_distance(zs).value
    dds = cosmology.angular_diameter_distance_z1z2(zd,zs).value
    ddt_reference = (1+zd)*dd*ds/dds
    cosmology = FlatLambdaCDM(H0=70*ddt_reference/parameters[0],Om0=.27)
    model = config['kwargs_model']
    lens=LensModel(model['lens_model_list'])
    image=ImageModel(ImageData(**config['kwargs_data']),PSF(**config['kwargs_psf']),lens,
        LightModel(model.get('source_light_model_list',[])),LightModel(model.get('lens_light_model_list',[])),
        PointSource(model.get('point_source_model_list',[]),lens_model=lens),kwargs_numerics=config.get('kwargs_numerics',{}))
    prediction=image.image(kwargs_lens=kwargs['lens'],kwargs_source=kwargs['source'],
                           kwargs_lens_light=kwargs['lens_light'],kwargs_ps=kwargs.get('point_source'))
    positions=np.asarray(config['image_positions'])
    fermat=lens.fermat_potential(positions[:,0],positions[:,1],kwargs['lens'])
    # Mpc/c to days, angular arcsecond squared to radians squared.
    delays=(fermat[1:]-fermat[0])*parameters[0]*3.085677581491367e19/299792.458/86400*(np.pi/(180*3600))**2
    api=KinematicsAPI(zd,zs,model,config['kwargs_aperture'],config['kwargs_seeing'],
        config.get('anisotropy_model','OM'),cosmo=cosmology,
        kwargs_numerics_galkin=config.get('kwargs_numerics_galkin',{}))
    dispersion=api.velocity_dispersion(kwargs['lens'],kwargs['lens_light'],config['kwargs_anisotropy'],
        r_eff=config['r_eff'],theta_E=kwargs['lens'][0]['theta_E'],gamma=kwargs['lens'][0].get('gamma',2))
    return {'image':np.asarray(prediction),'time_delays':np.asarray(delays),'velocity_dispersion':float(np.asarray(dispersion).mean())}


def strong_lensing(candidate,data,metadata):
    disjoint(data['development_lens_ids'],data['lens_ids'],'whole lens systems')
    scores=[]; diagnostics=[]
    require(metadata.get('rung') in (1,2), 'Rung 3 is not accurate enough for percent-level distance validation')
    for i,config in enumerate(metadata['cases']):
        bounds=np.asarray(config['bounds']); calls=0
        def forward(values):
            nonlocal calls
            calls+=1; require(calls<=config.get('forward_budget',2000),'forward-model budget exceeded')
            p=array(values,(len(bounds),),'physical lens parameters')
            require(np.all((p>=bounds[:,0])&(p<=bounds[:,1])),'lens parameters outside specified prior')
            return lens_forward(p,config)
        public={'parameter_names':config['parameter_names'],'bounds':bounds.tolist(),'forward':forward,
                'kinematics_sigma':config['kinematics_sigma'],'delay_sigma':config['delay_sigma'],
                'image_sigma':data[f'noise_{i}'].copy()}
        samples=array(candidate.infer_distance(data[f'image_{i}'].copy(),np.array(config['kwargs_psf']['kernel_point_source'],copy=True),
            data[f'delays_{i}'].copy(),data[f'kinematics_{i}'].copy(),copy.deepcopy(public)),name='distance and nuisance posterior')
        require(samples.ndim==2 and samples.shape[1]==len(bounds) and 32<=len(samples)<=4096,'return 32..4096 joint physical posterior samples')
        require(np.all((samples>=bounds[:,0])&(samples<=bounds[:,1])),'posterior outside physical priors')
        truth=float(data['true_ddt'][i]); normalized=crps(samples[:,0],truth)/truth
        residual=[]
        for p in samples[np.linspace(0,len(samples)-1,16).astype(int)]:
            predicted=lens_forward(p,config)
            residual.append(np.mean(((predicted['image']-data[f'image_{i}'])/data[f'noise_{i}'])**2)+
                np.mean(((predicted['time_delays']-data[f'delays_{i}'])/config['delay_sigma'])**2)+
                ((predicted['velocity_dispersion']-float(data[f'kinematics_{i}']))/config['kinematics_sigma'])**2)
        low,high=np.quantile(samples[:,0],[.05,.95])
        scores.append(normalized + .01*math.log1p(float(np.mean(residual))))
        diagnostics.append({'relative_crps':normalized,'relative_bias':float(samples[:,0].mean()/truth-1),
            'relative_width_90':float((high-low)/truth),'covers_truth_90':bool(low<=truth<=high),
            'forward_chi2_sum_per_channel':float(np.mean(residual)),'candidate_forward_calls':calls})
    return float(np.mean(scores)),{'metric':'relative_distance_CRPS_plus_forward_predictive_penalty','lenses':diagnostics,
        'coverage_90':float(np.mean([d['covers_truth_90'] for d in diagnostics]))}


def exoplanets(candidate,data,metadata):
    """Explicit cached TauREx forward-grid adaptation, no interpolated toy spectra."""
    disjoint(data['train_planet_ids'],data['planet_ids'],'complete planets')
    scores=[]; details=[]
    for i,config in enumerate(metadata['cases']):
        grid=data[f'grid_parameters_{i}']; spectra=data[f'grid_spectra_{i}']; bounds=np.asarray(config['bounds'])
        require(grid.shape[0]==spectra.shape[0] and np.all(np.isfinite(spectra)),'invalid source TauREx grid')
        require(grid.ndim==2 and grid.shape[1]==len(bounds),'parameter dimensions disagree')
        require(np.all((grid>=bounds[:,0])&(grid<=bounds[:,1])),'forward grid outside prior bounds')
        require(np.all(data[f'uncertainty_{i}']>0),'spectral errors must be positive')
        public=dict(config['planet_metadata'],parameter_names=config['parameter_names'],bounds=bounds.tolist(),
                    forward_grid_parameters=grid.copy(),forward_grid_spectra=spectra.copy())
        result=candidate.retrieve(data[f'spectrum_{i}'].copy(),data[f'uncertainty_{i}'].copy(),public)
        indices=array(result,name='TauREx grid posterior indices')
        require(indices.ndim==1 and 32<=len(indices)<=4096 and np.all(indices==np.floor(indices)), 'return 32..4096 integer grid sample indices (repetition allowed)')
        require(np.all((indices>=0)&(indices<len(grid))),'posterior indices outside forward grid')
        indices=indices.astype(int); samples=grid[indices]; reference=data[f'reference_posterior_{i}']; truth=data[f'truth_{i}']
        ranges=bounds[:,1]-bounds[:,0]; require(np.all(ranges>0),'invalid prior bounds')
        calibration=np.mean([crps(samples[:,j],truth[j])/ranges[j] for j in range(len(ranges))])
        discrepancy=np.mean([wasserstein_distance(samples[:,j],reference[:,j])/ranges[j] for j in range(len(ranges))])
        chi2=np.mean(((spectra[indices]-data[f'spectrum_{i}'])/data[f'uncertainty_{i}'])**2)
        scores.append(float(calibration+discrepancy+.01*np.log1p(chi2)))
        lo,hi=np.quantile(samples,[.05,.95],axis=0)
        details.append({'parameter_coverage_90':((lo<=truth)&(truth<=hi)).tolist(),'normalized_crps':float(calibration),
                        'reference_posterior_Wasserstein':float(discrepancy),'posterior_predictive_chi2_per_bin':float(chi2)})
    return float(np.mean(scores)),{'metric':'grid_posterior_calibration_reference_agreement_and_spectral_likelihood','planets':details,
        'adaptation':'posterior resampling on source TauREx grid, not continuous atmospheric retrieval; grid/opacity versions fixed'}


def visibility_forward(image,uv,pixel_radians):
    image=array(image,name='sky brightness'); uv=array(uv,name='uv baselines')
    require(image.ndim==2 and image.shape[0]==image.shape[1],'square image required')
    positions=(np.arange(image.shape[0])-(image.shape[0]-1)/2)*pixel_radians
    x,y=np.meshgrid(positions,positions,indexing='xy'); output=[]
    for block in np.array_split(uv,max(1,math.ceil(len(uv)/128))):
        output.extend(np.exp(-2j*np.pi*(block[:,0,None]*x.ravel()+block[:,1,None]*y.ravel()))@image.ravel())
    return np.asarray(output)


def interferometry(candidate,data,metadata):
    disjoint(data['development_source_ids'],data['source_ids'],'source models')
    disjoint(data['development_schedule_ids'],data['schedule_ids'],'observing schedules')
    losses=[]; details=[]
    for i,config in enumerate(metadata['cases']):
        public={'uv':data[f'uv_{i}'].copy(),'amplitudes':data[f'amplitude_{i}'].copy(),
            'closure_triangles':data[f'triangles_{i}'].copy(),'closure_phases':data[f'closure_phase_{i}'].copy()}
        image=array(candidate.reconstruct(public,copy.deepcopy(config),{'amplitude_sigma':data[f'amplitude_sigma_{i}'].copy(),
            'closure_sigma':data[f'closure_sigma_{i}'].copy()}),(config['pixels'],config['pixels']),'reconstructed image')
        require(np.all(image>=0),'sky brightness must be nonnegative')
        require(abs(image.sum()/config['flux_jy']-1)<.01,'image integrated flux outside 1 percent calibration constraint')
        predicted=visibility_forward(image,data[f'uv_{i}'],config['pixel_radians'])
        amp_chi2=np.mean(((np.abs(predicted)-data[f'amplitude_{i}'])/data[f'amplitude_sigma_{i}'])**2)
        # Triangles use signed one-based visibility indices, sign reverses baseline.
        triangles=data[f'triangles_{i}'].astype(int); oriented=predicted[np.abs(triangles)-1]
        oriented=np.where(triangles>0,oriented,np.conjugate(oriented))
        closure=np.angle(np.prod(oriented,axis=1)); error=np.angle(np.exp(1j*(closure-data[f'closure_phase_{i}'])))
        closure_chi2=np.mean((error/data[f'closure_sigma_{i}'])**2)
        truth=data[f'truth_image_{i}']; blur=config['resolution_fwhm_pixels']/math.sqrt(8*math.log(2))
        a=gaussian_filter(image,blur,mode='constant'); b=gaussian_filter(truth,blur,mode='constant')
        # Source-defined image centre is fixed; no candidate-dependent alignment.
        nrmse=float(np.linalg.norm(a-b)/np.linalg.norm(b))
        losses.append(nrmse+.01*np.log1p(amp_chi2+closure_chi2))
        details.append({'blurred_image_nrmse':nrmse,'amplitude_chi2_per_datum':float(amp_chi2),'closure_chi2_per_datum':float(closure_chi2)})
    return float(np.mean(losses)),{'metric':'resolution_matched_NRMSE_plus_amplitude_closure_penalty','cases':details}


def velocity_gradient(velocity,spacing):
    return np.stack([(np.roll(velocity,-1,axis=i)-np.roll(velocity,1,axis=i))/(2*spacing) for i in range(3)],axis=-1)


def filter_velocity(fine,width,stride):
    # Full periodic DNS boxes only: no false periodic wrapping on arbitrary cutouts.
    velocity=np.stack([uniform_filter(fine[...,i],size=width,mode='wrap') for i in range(3)],axis=-1)
    product=np.empty(fine.shape[:-1]+(3,3))
    for i in range(3):
        for j in range(3):
            product[...,i,j]=uniform_filter(fine[...,i]*fine[...,j],size=width,mode='wrap')-velocity[...,i]*velocity[...,j]
    return velocity[::stride,::stride,::stride],product[::stride,::stride,::stride]


def project_solenoidal(field,spacing):
    n=field.shape[0]; k=2*np.pi*np.fft.fftfreq(n,d=spacing); grid=np.stack(np.meshgrid(k,k,k,indexing='ij'),axis=-1)
    spectrum=np.fft.fftn(field,axes=(0,1,2)); norm=np.sum(grid*grid,axis=-1); norm[0,0,0]=1
    spectrum-=grid*np.sum(grid*spectrum,axis=-1)[...,None]/norm[...,None]
    return np.fft.ifftn(spectrum,axes=(0,1,2)).real


def closure_rollout(candidate,initial,spacing,width,viscosity,dt,steps):
    velocity=initial.copy(); max_energy=np.mean(velocity**2)*4
    def rhs(u):
        grad=velocity_gradient(u,spacing)
        stress=array(candidate.closure(u.copy(),grad.copy(),width),u.shape[:-1]+(3,3),'subgrid stress')
        divergence=sum((np.roll(stress[..., :,j],-1,axis=j)-np.roll(stress[..., :,j],1,axis=j))/(2*spacing) for j in range(3))
        lap=sum((np.roll(u,-1,axis=j)+np.roll(u,1,axis=j)-2*u)/spacing**2 for j in range(3))
        return project_solenoidal(-np.einsum('...j,...ij->...i',u,grad)-divergence+viscosity*lap,spacing)
    for _ in range(steps):
        k1=rhs(velocity); velocity=project_solenoidal(velocity+dt*rhs(velocity+.5*dt*k1),spacing)
        require(np.all(np.isfinite(velocity)) and np.mean(velocity**2)<=max_energy,'unstable coarse-flow rollout')
    return velocity


def turbulence(candidate,data,metadata):
    disjoint(data['development_block_ids'],data['block_ids'],'DNS space-time blocks')
    require(metadata.get('full_periodic_boxes') is True,'periodic filter requires complete periodic source boxes, not arbitrary cutouts')
    errors=[]; diagnostics=[]
    for i,config in enumerate(metadata['cases']):
        fine=array(data[f'fine_{i}'],name='fine DNS velocity'); stride=config['stride']; width=config['filter_cells']
        require(fine.ndim==4 and fine.shape[-1]==3 and len(set(fine.shape[:3]))==1,'cubic 3D DNS velocity required')
        velocity,truth=filter_velocity(fine,width,stride); spacing=config['fine_spacing']*stride; delta=config['fine_spacing']*width
        grad=velocity_gradient(velocity,spacing)
        prediction=array(candidate.closure(velocity.copy(),grad.copy(),delta),truth.shape,'subgrid stress')
        require(np.allclose(prediction,np.swapaxes(prediction,-1,-2),rtol=1e-5,atol=1e-8),'stress must be symmetric')
        moved=array(candidate.closure(velocity+np.array([.83,-.21,.54]),grad.copy(),delta),truth.shape)
        require(np.allclose(moved,prediction,rtol=1e-3,atol=1e-6),'closure violates Galilean invariance')
        # Cyclic permutation is a proper rotation of both space and vector axes.
        rotated=np.transpose(velocity,(1,2,0,3))[...,[1,2,0]]; rotated_grad=velocity_gradient(rotated,spacing)
        result=array(candidate.closure(rotated,rotated_grad,delta),truth.shape)
        expected=np.transpose(prediction,(1,2,0,3,4))[...,[1,2,0],:][...,:,[1,2,0]]
        require(np.allclose(result,expected,rtol=2e-3,atol=1e-6),'closure violates cyclic rotational consistency')
        scale=max(np.sqrt(np.mean(truth**2)),1e-12); stress_error=float(np.sqrt(np.mean((prediction-truth)**2))/scale)
        transfer_true=-np.einsum('...ij,...ij->...',truth,grad); transfer_pred=-np.einsum('...ij,...ij->...',prediction,grad)
        transfer_error=float(np.sqrt(np.mean((transfer_true-transfer_pred)**2))/max(np.sqrt(np.mean(transfer_true**2)),1e-12))
        final=closure_rollout(candidate,velocity,spacing,delta,config['viscosity'],config['dt'],config['steps'])
        reference,_=filter_velocity(data[f'fine_future_{i}'],width,stride)
        spectrum=np.abs(np.fft.fftn(final,axes=(0,1,2)))**2; expected_spectrum=np.abs(np.fft.fftn(reference,axes=(0,1,2)))**2
        spectrum_error=float(np.sum(np.abs(spectrum-expected_spectrum))/np.sum(expected_spectrum))
        errors.append(stress_error+transfer_error+spectrum_error)
        diagnostics.append({'stress_nrmse':stress_error,'energy_transfer_nrmse':transfer_error,'rollout_spectral_relative_L1':spectrum_error})
    return float(np.mean(errors)),{'metric':'stress_energy_transfer_and_rollout_spectrum_error','blocks':diagnostics}


def quantum_model():
    return {'duration_ns':40.,'steps':80,'anharmonicity_rad_ns':-2*np.pi*.25,'amplitude_bound_rad_ns':.4,
        'slew_bound_rad_ns_per_ns':.12,'detuning_bounds_rad_ns':[-2*np.pi*.002,2*np.pi*.002],
        'drive_scale_bounds':[.97,1.03],'T1_ns':25000.,'Tphi_ns':40000.}


def quantum_channel(pulses,model,detuning,drive_scale,*,method='expm'):
    a=np.diag(np.sqrt([1.,2.]),1).astype(complex); number=a.conj().T@a; ident=np.eye(3)
    collapse=[a/math.sqrt(model['T1_ns']),number*math.sqrt(2/model['Tphi_ns'])]
    drift=detuning*number+.5*model['anharmonicity_rad_ns']*number@(number-ident)
    dissipator=np.zeros((9,9),complex)
    for c in collapse:
        cc=c.conj().T@c
        dissipator+=np.kron(c.conj(),c)-.5*(np.kron(ident,cc)+np.kron(cc.T,ident))
    channel=np.eye(9,dtype=complex); dt=model['duration_ns']/len(pulses)
    for x,y in pulses:
        h=drift+.5*drive_scale*(x*(a+a.conj().T)+1j*y*(a-a.conj().T))
        generator=-1j*(np.kron(ident,h)-np.kron(h.T,ident))+dissipator
        if method=='expm':
            channel=expm(dt*generator)@channel
        else:
            from scipy.integrate import solve_ivp
            solved=solve_ivp(lambda t,v:(generator@v.reshape(9,9)).ravel(),[0,dt],channel.ravel(),method='DOP853',rtol=2e-10,atol=2e-12)
            require(solved.success,'independent quantum integration failed')
            channel=solved.y[:,-1].reshape(9,9)
    return channel


def channel_metrics(channel):
    zero=np.array([1,0,0],complex); one=np.array([0,1,0],complex)
    states=[zero,one,(zero+one)/np.sqrt(2),(zero-one)/np.sqrt(2),(zero+1j*one)/np.sqrt(2),(zero-1j*one)/np.sqrt(2)]
    gate=np.array([[0,1,0],[1,0,0],[0,0,1]],complex); fidelity=[]; leakage=[]
    for state in states:
        rho=np.outer(state,state.conj()); output=(channel@rho.ravel(order='F')).reshape(3,3,order='F')
        require(abs(np.trace(output)-1)<1e-7 and np.linalg.eigvalsh(output).min()>-1e-7,'nonphysical channel')
        target=gate@state; fidelity.append(float(np.real(target.conj()@output@target))); leakage.append(float(output[2,2].real))
    return 1-float(np.mean(fidelity)),float(np.mean(leakage))


def quantum_control(candidate):
    model=quantum_model(); start=time.perf_counter()
    pulses=array(candidate.pulse('X_pi',copy.deepcopy(model)),(model['steps'],2),'IQ pulse')
    dt=model['duration_ns']/model['steps']
    require(np.max(np.linalg.norm(pulses,axis=1))<=model['amplitude_bound_rad_ns']+1e-12,'pulse amplitude bound exceeded')
    require(np.max(np.linalg.norm(np.diff(np.vstack([np.zeros((1,2)),pulses,np.zeros((1,2))]),axis=0),axis=1))/dt<=model['slew_bound_rad_ns_per_ns']+1e-12,'pulse slew/boundary bound exceeded')
    errors=[]; leak=[]
    # A fixed 3x3 grid of imperfections is withheld from the pulse API as cases.
    for detuning in np.linspace(*model['detuning_bounds_rad_ns'],3):
        for scale in np.linspace(*model['drive_scale_bounds'],3):
            infidelity,leakage=channel_metrics(quantum_channel(pulses,model,detuning,scale)); errors.append(infidelity); leak.append(leakage)
    coarse=quantum_channel(pulses,model,0,1)
    independent=quantum_channel(np.repeat(pulses,2,axis=0),model,0,1,method='DOP853')
    integration_error=float(np.max(np.abs(coarse-independent)))
    require(integration_error<2e-7,'independent refined integration disagrees')
    return float(np.mean(errors)+max(errors)),{'metric':'mean_plus_worst_robust_average_gate_infidelity','mean_infidelity':float(np.mean(errors)),
        'worst_infidelity':max(errors),'mean_leakage':float(np.mean(leak)),'independent_integration_max_error':integration_error,
        'seconds':time.perf_counter()-start,'physical_model':'three-level Duffing transmon with Lindblad relaxation/dephasing; no hardware claim'}


def quantum_seed(target,model):
    t=(np.arange(model['steps'])+.5)*model['duration_ns']/model['steps']; width=model['duration_ns']/6
    envelope=np.exp(-.5*((t-model['duration_ns']/2)/width)**2)
    envelope-=np.exp(-.5*(model['duration_ns']/2/width)**2)
    envelope*=np.pi/(np.sum(envelope)*model['duration_ns']/model['steps'])
    derivative=np.gradient(envelope,model['duration_ns']/model['steps'])
    return np.column_stack([envelope,-derivative/model['anharmonicity_rad_ns']])


def parratt(q,parameters,solvent_sld,q_fwhm=None):
    """Independent four-medium Parratt recursion; lengths A, SLD 1e-6/A^2."""
    oxide,film,dry,solvent_fraction,roughness,background=np.asarray(parameters,float)
    rho=np.array([2.07,3.47,dry+solvent_fraction*solvent_sld,solvent_sld])*1e-6
    q=np.asarray(q,float)
    if q_fwhm is not None:
        nodes,weights=np.polynomial.hermite.hermgauss(15)
        shifted=np.maximum(1e-8,q[:,None]+np.asarray(q_fwhm)[:,None]/math.sqrt(8*math.log(2))*math.sqrt(2)*nodes)
        return (parratt(shifted.ravel(),parameters,solvent_sld).reshape(len(q),-1)@weights)/math.sqrt(np.pi)
    kz=np.sqrt((q[:,None]/2)**2-4*np.pi*(rho[None,:]-rho[0])+0j)
    thickness=[0,oxide,film,0]; reflection=np.zeros(len(q),complex)
    for j in range(2,-1,-1):
        interface=(kz[:,j]-kz[:,j+1])/(kz[:,j]+kz[:,j+1]+1e-300)
        interface*=np.exp(-2*kz[:,j]*kz[:,j+1]*roughness**2)
        phase=np.exp(2j*kz[:,j+1]*thickness[j+1])
        reflection=(interface+reflection*phase)/(1+interface*reflection*phase)
    return np.abs(reflection)**2+background


def reflectometry(candidate,data,metadata):
    require(metadata.get('split_unit')=='complete_contrast','reflection observations must split complete contrasts, not neighboring q points')
    bounds=np.asarray(metadata['bounds']); losses=[]; details=[]
    for case in metadata['cases']:
        train=[]
        for identifier in case['train']:
            values=data[identifier]
            train.append({'q':values[:,0].copy(),'reflectivity':values[:,1].copy(),'errors':values[:,2].copy(),
                          'q_fwhm':values[:,3].copy(),'solvent_sld':metadata['contrasts'][identifier]})
        require(case['test'] not in case['train'],'training/test contrast overlap')
        samples=array(candidate.infer_profile(train,bounds.tolist(),{'sample_id':case['sample_id'],
            'parameter_names':['oxide_A','film_A','dry_SLD','solvent_fraction','roughness_A','background'],
            'solvent_sld_test':metadata['contrasts'][case['test']]}),name='SLD profile posterior')
        require(samples.ndim==2 and samples.shape[1]==6 and 32<=len(samples)<=4096,'return 32..4096 six-parameter posterior samples')
        require(np.all((samples>=bounds[:,0])&(samples<=bounds[:,1])),'profile posterior violates physical bounds')
        values=data[case['test']]; selection=samples[np.linspace(0,len(samples)-1,min(128,len(samples))).astype(int)]
        predictions=np.array([parratt(values[:,0],p,metadata['contrasts'][case['test']],values[:,3]) for p in selection])
        # Proper log posterior predictive density relative to noise normalization.
        from scipy.special import logsumexp
        residual=(predictions-values[:,1])/values[:,2]
        predictive_nll=float(np.mean(-logsumexp(-.5*residual**2,axis=0)+math.log(len(predictions))))
        truth_score=0.
        if 'truth_parameters' in case:
            truth=np.asarray(case['truth_parameters']); truth_score=float(np.mean([crps(samples[:,j],truth[j])/(bounds[j,1]-bounds[j,0]) for j in range(6)]))
        losses.append(predictive_nll+truth_score)
        details.append({'track':case['track'],'sample_id':case['sample_id'],'held_out_contrast':case['test'],
                        'predictive_nll_above_noise_constant':predictive_nll,'truth_normalized_crps':truth_score if 'truth_parameters' in case else None})
    return float(np.mean(losses)),{'metric':'held_out_contrast_posterior_predictive_nll_plus_simulated_truth_CRPS','cases':details,
        'experimental_samples':len({c['sample_id'] for c in metadata['cases'] if c['track']=='experimental'}),
        'limitation':'Measured curves are not exact profile truth. Single experimental sample, three contrasts; no cross-sample generalization claim.'}


def reflectometry_seed(training,bounds,metadata):
    from scipy.optimize import least_squares
    bounds=np.asarray(bounds); lo=bounds[:,0]; hi=bounds[:,1]; ranges=hi-lo
    def residual(unit):
        parameters=lo+ranges*unit
        return np.concatenate([(parratt(item['q'],parameters,item['solvent_sld'],item['q_fwhm'])-item['reflectivity'])/item['errors'] for item in training])
    starts=[np.array([10,210,.3,.03,3,1.5e-5]),np.array([12,110,.5,.06,5,2e-5]),np.array([8,320,.2,.02,4,1e-5])]
    fits=[least_squares(residual,np.clip((x-lo)/ranges,.001,.999),bounds=(np.zeros(6),np.ones(6)),max_nfev=250) for x in starts]
    best=min(fits,key=lambda r:np.sum(r.fun**2)); covariance=np.linalg.pinv(best.jac.T@best.jac,rcond=1e-8)
    draws=np.random.default_rng(4911).multivariate_normal(best.x,covariance,size=256,check_valid='ignore')
    return lo+ranges*np.clip(draws,0,1)


def xy_observables(theta):
    energy=-np.mean(np.cos(theta-np.roll(theta,1,0))+np.cos(theta-np.roll(theta,1,1)))
    magnetization=abs(np.mean(np.exp(1j*theta)))
    return np.array([energy,magnetization])


def xy_kernel(theta,temperature,kernel,rng):
    """Only evaluator-owned invariant kernels; never executes candidate transitions."""
    n=len(theta)
    if kernel=='wolff':
        axis=rng.uniform(-np.pi,np.pi); projection=np.cos(theta-axis)
        selected=np.zeros(theta.shape,bool); origin=(int(rng.integers(n)),int(rng.integers(n)))
        selected[origin]=True; queue=[origin]
        for i,j in queue:
            for a,b in [((i+1)%n,j),((i-1)%n,j),(i,(j+1)%n),(i,(j-1)%n)]:
                coupling=projection[i,j]*projection[a,b]
                if not selected[a,b] and coupling>0 and rng.random() < -math.expm1(-2*coupling/temperature):
                    selected[a,b]=True; queue.append((a,b))
        theta[selected]=(2*axis+np.pi-theta[selected]+np.pi)%(2*np.pi)-np.pi
    else:
        require(n%2==0,'checkerboard kernels require even lattice size')
        parity=np.indices(theta.shape).sum(axis=0)%2
        for color in (0,1):
            neighbors=sum(np.exp(1j*np.roll(theta,shift,axis)) for axis in (0,1) for shift in (-1,1))
            mask=parity==color
            if kernel=='overrelax':
                theta[mask]=2*np.angle(neighbors[mask])-theta[mask]
            elif kernel=='metropolis':
                proposed=theta+rng.uniform(-np.pi,np.pi,theta.shape)
                delta=-np.real(np.exp(-1j*proposed)*neighbors)+np.real(np.exp(-1j*theta)*neighbors)
                accept=mask&(np.log(rng.random(theta.shape)) < -delta/temperature)
                theta[accept]=proposed[accept]
            else:
                raise CandidateError('unknown trusted XY kernel')
    theta[:]=(theta+np.pi)%(2*np.pi)-np.pi


def xy_chain(temperature,size,kernels,sweeps,warmup,seed):
    rng=np.random.default_rng(seed); theta=rng.uniform(-np.pi,np.pi,(size,size)); values=[]
    for step in range(sweeps):
        xy_kernel(theta,temperature,kernels[step%len(kernels)],rng)
        if step>=warmup:
            values.append(xy_observables(theta))
    return np.asarray(values)


def xy_monte_carlo(candidate,data,metadata):
    scores=[]; records=[]
    for i,case in enumerate(metadata['cases']):
        size=case['size']; temperature=case['temperature']; sweeps=case['sweeps']; warmup=case['warmup']
        schedule=candidate.schedule(temperature,size,{'site_units':sweeps*size*size,'warmup_site_units':warmup*size*size,
            'kernel_cost_site_units':size*size,'allowed':['metropolis','overrelax','wolff']})
        require(isinstance(schedule,(list,tuple)) and 1<=len(schedule)<=64,'schedule must list 1..64 trusted kernels')
        require(all(isinstance(x,str) and x in ('metropolis','overrelax','wolff') for x in schedule),'unrecognized kernel')
        require(any(x in ('metropolis','wolff') for x in schedule),'pure overrelaxation is not an ergodic sampler')
        reference=data['reference_means'][i]; reference_se=data['reference_standard_errors'][i]; scales=data['observable_scales'][i]
        require(np.all(reference_se/scales < .08),'reference uncertainty too large for scoring')
        estimates=[]; lag=[]
        for chain in range(case['chains']):
            values=xy_chain(temperature,size,schedule,sweeps,warmup,99173+1000*i+chain)
            estimates.append(values.mean(axis=0)); lag.append([float(np.corrcoef(values[:-1,j],values[1:,j])[0,1]) if np.std(values[:,j])>1e-12 else 1. for j in range(2)])
        estimates=np.asarray(estimates); mse=np.mean(((estimates-reference)/scales)**2)
        scores.append(float(mse)); records.append({'temperature':temperature,'size':size,'mean_observables':estimates.mean(axis=0).tolist(),
            'independent_chain_standard_errors':(estimates.std(axis=0,ddof=1)/math.sqrt(len(estimates))).tolist(),
            'reference_means':reference.tolist(),'reference_standard_errors':reference_se.tolist(),'lag1_autocorrelation':np.mean(lag,axis=0).tolist(),
            'charged_site_units_per_chain':sweeps*size*size,'normalized_MSE':float(mse)})
    return float(np.mean(scores)),{'metric':'independent_chain_equilibrium_observable_normalized_MSE_at_fixed_work','cases':records,
        'reference':'long independent mixed-kernel chains, numerical reference with explicit uncertainty; not exact equilibrium truth'}


def anamak_equilibrium(profile,grid=33):
    from freegsnke import build_machine,equilibrium_update,GSstaticsolver
    from freegsnke.jtor_update import Lao85
    theta=np.linspace(0,2*np.pi,8,endpoint=False)
    active={i:{'R':[float(1+.7*np.cos(t))],'Z':[float(.7*np.sin(t))],'dR':.05,'dZ':.05,
               'resistivity':1.55e-8,'polarity':1,'multiplier':1} for i,t in enumerate(theta)}
    passive=[{'R':float(1+.5*np.cos(t)),'Z':float(.5*np.sin(t)),'dR':.02,'dZ':.02,'resistivity':5.5e-7}
             for t in np.linspace(0,2*np.pi,50,endpoint=False)]
    limiter=[{'R':float(1+.45*np.cos(t)),'Z':float(.45*np.sin(t))} for t in np.linspace(0,2*np.pi,101,endpoint=False)]
    machine=build_machine.tokamak(active_coils_data=active,passive_coils_data=passive,limiter_data=limiter,wall_data=limiter)
    eq=equilibrium_update.Equilibrium(machine,Rmin=.1,Rmax=1.9,Zmin=-.8,Zmax=.8,nx=grid,ny=2*grid-1)
    profiles=Lao85(eq,Ip=profile['Ip'],fvac=.5,alpha=[profile['alpha']],beta=[profile['beta']])
    return eq,profiles,GSstaticsolver.NKGSsolver(eq)


def coil_inverse(profile,target,grid=33):
    from freegsnke.inverse import Inverse_optimizer
    eq,profiles,solver=anamak_equilibrium(profile,grid)
    rx,zx,rout=target['x_radius'],target['x_height'],target['outer_radius']
    constrain=Inverse_optimizer(null_points=[[rx,rx],[zx,-zx]],isoflux_set=np.array([[[rx,rx,rout],[zx,-zx,0.]]]),
                                weight_isoflux=1.,weight_nulls=.8)
    solver.inverse_solve(eq=eq,profiles=profiles,constrain=constrain,target_relative_tolerance=1e-5,
        target_relative_psit_update=1e-3,verbose=False,l2_reg=np.array([1e-12]*8),force_up_down_symmetric=True)
    return eq,profiles,solver


def coil_currents(eq):
    return np.array([float(eq.tokamak.coils[i][1].current) for i in range(8)])


def coil_forward(currents,profile,grid,initial_psi=None):
    eq,profiles,solver=anamak_equilibrium(profile,grid)
    all_currents=np.zeros(58); all_currents[:8]=currents
    eq.tokamak.set_all_coil_currents(all_currents)
    if initial_psi is not None:
        eq.plasma_psi=np.array(initial_psi,copy=True)
    solver.solve(eq,profiles,constrain=None,target_relative_tolerance=1e-8,verbose=False)
    residual=solver.F_function(eq.plasma_psi.ravel(),eq.tokamak_psi.ravel(),profiles)
    relative=solver.relative_norm_residual(residual,eq.plasma_psi.ravel())
    require(np.isfinite(relative) and relative<2e-6,'Grad-Shafranov solve did not converge')
    require(getattr(profiles,'opt',None) is not None and len(profiles.opt)>0 and getattr(profiles,'xpt',None) is not None and len(profiles.xpt)>0,'missing closed plasma O-point/X-point topology')
    require(not bool(profiles.flag_limiter),'target requires diverted plasma, not limiter contact')
    return eq,profiles,solver,float(relative)


def tokamak(candidate,data,metadata):
    require(metadata.get('freegsnke_version')=='3.1.0','source solver version must be pinned')
    import importlib.metadata
    require(importlib.metadata.version('freegsnke')=='3.1.0','install freegsnke==3.1.0')
    scores=[]; results=[]
    for i,case in enumerate(metadata['cases']):
        machine={'name':'Anamak','coil_radii':(1+.7*np.cos(np.arange(8)*np.pi/4)).tolist(),
            'coil_heights':(.7*np.sin(np.arange(8)*np.pi/4)).tolist(),'current_bounds_A':[-8e5,8e5],
            'coarse_grid':case['coarse_grid']}
        target=dict(case['target'],boundary=data[f'boundary_{i}'].copy(),magnetic_axis=data[f'axis_{i}'].copy())
        currents=array(candidate.design_coils(machine,target,dict(case['profile'])),(8,),'active-coil currents')
        require(np.max(np.abs(currents))<=8e5,'coil current bound exceeded')
        errors=[]; residuals=[]; axes=[]
        for label in ('coarse','fine'):
            grid=case[label+'_grid']; initial=data[f'{label}_initial_psi_{i}']
            eq,profiles,solver,residual=coil_forward(currents,case['profile'],grid,initial)
            boundary=data[f'boundary_{i}']; flux=eq.psiRZ(boundary[:,0],boundary[:,1]); axis=np.asarray(eq.magneticAxis())[:2]
            require(.55<axis[0]<1.45 and abs(axis[1])<.45,'magnetic axis outside limiter interior')
            # Boundary is a target flux surface; normalize by axis-boundary span.
            axis_flux=float(eq.psiRZ(*axis)); span=max(abs(axis_flux-float(np.mean(flux))),1e-8)
            error=float(np.std(flux)/span + np.linalg.norm(axis-data[f'axis_{i}'])/.45)
            errors.append(error); residuals.append(residual); axes.append(axis)
        require(np.linalg.norm(axes[0]-axes[1])<.05,'equilibrium axis not converged under mesh refinement')
        scores.append(max(errors)); results.append({'currents_A':currents.tolist(),'coarse_error':errors[0],
            'refined_error':errors[1],'relative_GS_residuals':residuals,'axis_refinement_shift_m':float(np.linalg.norm(axes[0]-axes[1]))})
    return float(np.mean(scores)),{'metric':'worst_resolution_boundary_flux_and_magnetic_axis_error','cases':results,
        'model':'Published idealized Anamak geometry, static free-boundary Lao85 equilibria; not experimental operation'}


def coil_seed(machine,target,profile):
    eq,_,_=coil_inverse(profile,target,machine['coarse_grid'])
    return coil_currents(eq)


def shear_seed(images,psf,metadata):
    def moments(image):
        yy,xx=np.indices(image.shape); weight=np.maximum(image,0); total=max(weight.sum(),1e-12)
        x=(weight*xx).sum()/total; y=(weight*yy).sum()/total
        return np.array([(weight*(xx-x)**2).sum(),(weight*(yy-y)**2).sum(),(weight*(xx-x)*(yy-y)).sum()])/total
    point=moments(psf); galaxies=np.array([moments(im)-point for im in images]); denom=galaxies[:,:2].sum(axis=1)
    useful=denom>1e-6; ellipticity=np.column_stack([galaxies[:,0]-galaxies[:,1],2*galaxies[:,2]])[useful]/denom[useful,None]
    return np.mean(np.clip(ellipticity,-1,1),axis=0)/2 if len(ellipticity) else np.zeros(2)


def gw_seed(h1,l1,metadata):
    from scipy.signal import welch,find_peaks
    sample_rate=metadata['sample_rate_hz']; energies=[]
    for strain in (h1,l1):
        f,p=welch(strain,fs=sample_rate,nperseg=int(sample_rate*2)); frequency=np.fft.rfftfreq(len(strain),1/sample_rate)
        white=np.fft.irfft(np.fft.rfft(strain)/np.sqrt(np.maximum(np.interp(frequency,f,p),1e-60)),n=len(strain))
        energies.append(uniform_filter(white**2,size=max(1,int(.1*sample_rate))))
    ranking=np.sqrt(energies[0]*energies[1]); peaks,_=find_peaks(ranking,distance=max(1,int(.5*sample_rate)))
    return np.column_stack([metadata['epoch']+peaks/sample_rate,ranking[peaks]])


def shower_seed(training):
    showers=training['showers']; energies=training['incident_energies']
    def sample(incident_energies,rng):
        output=[]
        for energy in incident_energies:
            indices=np.flatnonzero(energies==energy)
            if len(indices):output.append(showers[rng.choice(indices)])
            else:
                index=np.argmin(abs(np.log(energies/energy)));output.append(showers[index]*energy/energies[index])
        return np.asarray(output)
    return sample


def tracking_seed(hits,cells,metadata):
    from sklearn.cluster import DBSCAN
    xyz=hits[:,1:4]; radius=np.linalg.norm(xyz,axis=1); transverse=np.maximum(np.linalg.norm(xyz[:,:2],axis=1),1e-9)
    features=np.column_stack([xyz[:,0]/transverse,xyz[:,1]/transverse,xyz[:,2]/np.maximum(radius,1e-9)])
    labels=DBSCAN(eps=.018,min_samples=3,n_jobs=1).fit_predict(features); out=labels+1
    noise=np.flatnonzero(labels<0);out[noise]=np.arange(len(noise))+max(out)+1
    return out


def collider_seed(control):
    from sklearn.ensemble import IsolationForest
    center=np.median(control,axis=0); scale=np.maximum(np.std(control,axis=0),1e-10)
    model=IsolationForest(n_estimators=80,max_samples=min(1024,len(control)),random_state=219).fit((control-center)/scale)
    class Ranker:
        def score(self,events):return -model.score_samples((events-center)/scale)
    return Ranker()


def distance_seed(image,psf,time_delays,kinematics,metadata):
    from scipy.optimize import least_squares
    bounds=np.asarray(metadata['bounds']); low,high=bounds.T
    def residual(unit):
        result=metadata['forward'](low+unit*(high-low))
        return np.r_[((result['image']-image)/metadata['image_sigma']).ravel(),
            ((result['time_delays']-time_delays)/metadata['delay_sigma']).ravel(),
            (result['velocity_dispersion']-float(kinematics))/metadata['kinematics_sigma']]
    fit=least_squares(residual,np.full(len(bounds),.5),bounds=(np.zeros(len(bounds)),np.ones(len(bounds))),max_nfev=50)
    covariance=np.linalg.pinv(fit.jac.T@fit.jac,rcond=1e-8)
    samples=np.random.default_rng(2891).multivariate_normal(fit.x,covariance,size=128,check_valid='ignore')
    return low+np.clip(samples,0,1)*(high-low)


def atmosphere_seed(spectrum,uncertainty,metadata):
    spectra=np.asarray(metadata['forward_grid_spectra']); log_probability=-.5*np.sum(((spectra-spectrum)/uncertainty)**2,axis=1)
    probability=np.exp(log_probability-log_probability.max());probability/=probability.sum()
    return np.random.default_rng(127).choice(len(spectra),size=512,p=probability)


def imaging_seed(visibilities,metadata,noise):
    from scipy.optimize import minimize
    n=metadata['pixels']; initial=np.ones((n,n))*metadata['flux_jy']/(n*n); uv=visibilities['uv']
    def loss(flat):
        image=np.exp(flat-flat.max());image=image.reshape(n,n)*metadata['flux_jy']/image.sum()
        predicted=visibility_forward(image,uv,metadata['pixel_radians']); triangles=visibilities['closure_triangles'].astype(int)
        oriented=predicted[np.abs(triangles)-1]; oriented=np.where(triangles>0,oriented,oriented.conj())
        phase=np.angle(np.prod(oriented,axis=1)); delta=np.angle(np.exp(1j*(phase-visibilities['closure_phases'])))
        return np.mean(((np.abs(predicted)-visibilities['amplitudes'])/noise['amplitude_sigma'])**2)+np.mean((delta/noise['closure_sigma'])**2)+.001*np.mean(np.diff(image,axis=0)**2)
    fit=minimize(loss,np.log(initial.ravel()),method='L-BFGS-B',options={'maxiter':20,'maxfun':20000})
    values=np.exp(fit.x-fit.x.max()).reshape(n,n);return values*metadata['flux_jy']/values.sum()


def closure_seed(velocity,gradients,filter_width):
    strain=.5*(gradients+np.swapaxes(gradients,-1,-2)); magnitude=np.sqrt(2*np.sum(strain**2,axis=(-1,-2)))
    eddy_viscosity=(.17*filter_width)**2*magnitude
    # Deviatoric Smagorinsky plus nonnegative isotropic gradient-model energy.
    isotropic=filter_width**2*np.sum(gradients**2,axis=(-1,-2))/36
    return -2*eddy_viscosity[...,None,None]*strain+isotropic[...,None,None]*np.eye(3)


def evaluate(candidate,parameters):
    proposal=parameters['proposal_id']
    if proposal in ('P03','P07','P10') and not parameters.get('_physics_worker'):
        import sys
        environment=Path(__file__).resolve().parents[3]/'.cache'/'physics-env'
        if Path(sys.prefix).resolve()!=environment.resolve():
            return isolated_physics_evaluate(candidate,parameters,environment)
    if proposal=='P12':return quantum_control(candidate)
    data,metadata=load_pack(proposal,parameters.get('data_directory'))
    evaluators={'P01':weak_lensing,'P02':gravitational_waves,'P03':surface_code,'P04':calorimeter,'P05':tracking,
        'P06':collider,'P07':strong_lensing,'P08':exoplanets,'P09':interferometry,'P10':tokamak,
        'P11':turbulence,'P13':reflectometry,'P14':xy_monte_carlo}
    require(proposal in evaluators,'unknown physics proposal')
    score,details=evaluators[proposal](candidate,data,metadata)
    if proposal in ('P03','P07','P10'):
        import importlib.metadata
        packages=['numpy','scipy']+({'P03':['stim','pymatching'],'P07':['lenstronomy','astropy'],'P10':['freegsnke','freegs4e']}[proposal])
        details['scientific_library_versions']={name:importlib.metadata.version(name) for name in packages}
    require(np.isfinite(score),'nonfinite scientific score')
    details['source_data_sha256']=metadata['sha256'];details['source_kind']=metadata['source_kind']
    return score,details


def isolated_physics_evaluate(candidate,parameters,environment):
    """Pinned optional solver environment, callable through the normal evaluator."""
    import subprocess
    python=Path(environment)/'bin'/'python'
    require(python.is_file(),'Prepare .cache/physics-env using scripts/prepare_physics_expansion.py --setup-environment')
    candidate_path=getattr(candidate,'__file__',None)
    require(candidate_path is not None,'isolated physics evaluation needs a candidate program file')
    worker_parameters=dict(parameters,_physics_worker=True)
    script="from autoresearch_suite.runtime import load_program; from autoresearch_suite.science_physics_expansion import evaluate; import sys,json; score,details=evaluate(load_program(sys.argv[1]),json.loads(sys.argv[2])); print('_SCIEL_PHYSICS_RESULT_'+json.dumps([score,details],allow_nan=False))"
    environment_variables=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]),MPLCONFIGDIR=str(Path(environment)/'matplotlib-cache'))
    result=subprocess.run([str(python),'-c',script,str(candidate_path),json.dumps(worker_parameters)],capture_output=True,text=True,timeout=850,env=environment_variables)
    require(result.returncode==0,'isolated physics evaluation failed: '+result.stderr[-1800:])
    lines=[line for line in result.stdout.splitlines() if line.startswith('_SCIEL_PHYSICS_RESULT_')]
    require(len(lines)==1,'isolated physics worker did not return exactly one result')
    score,details=json.loads(lines[0].removeprefix('_SCIEL_PHYSICS_RESULT_'))
    details['execution_environment']='.cache/physics-env';return float(score),details
