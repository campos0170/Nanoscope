"""Independent numerical reference and lifecycle checks for raw preparation."""
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
import pytest
from scipy.signal import filtfilt, iirnotch
from scipy.ndimage import median_filter, binary_dilation
from nanoscope.analysis import manual_preparation as prep
from nanoscope.analysis.cancel import OperationCancelled
from nanoscope.analysis.incubation_detection import load_prepared_recording
from nanoscope.analysis.ml_preprocess import MLPreprocessConfig

@pytest.fixture
def source(tmp_path, monkeypatch):
    path=tmp_path/'test.abf';path.write_bytes(b'ABF test source')
    counts=np.random.default_rng(19).integers(-710,-680,(9000,2),dtype=np.int16)
    counts[1400:1450,0]-=160;counts[5400:5550,0]-=200
    gain=np.array([0.30517576675492886,0.03051757880712104]);offsets=np.array([0.,0.])
    class Native:
        header={'signal_channels':np.rec.fromarrays([gain,offsets],names=['gain','offset'])}
        def segment_count(self,block):return 1
        def get_analogsignal_chunk(self,*,i_start,i_stop,**kwargs):return counts[i_start:i_stop]
        def rescale_signal_raw_to_float(self,raw,dtype):
            out=raw.astype(dtype);out*=gain;out+=offsets;return out
    class Reader:
        def probe(self):
            return SimpleNamespace(meta=SimpleNamespace(sample_rate_hz=5000.,n_samples=len(counts),
                t0_s=3.5,format_name='Axon ABF',notes=(),issues=(),channels=[
                SimpleNamespace(index=0,name='IN11',raw_units='pA'),
                SimpleNamespace(index=1,name='IN14',raw_units='mV')]))
        def _open_reader(self):return Native()
    monkeypatch.setattr(prep,'_reader',lambda p:Reader())
    return path,counts,gain

def config(**changes):
    return MLPreprocessConfig(notch_freqs=(60.,120.),notch_q=30.,notch_enabled=True,
        notch_float32=False,baseline_method='masked_median',baseline_decim=5,
        masked_rough_s=.05,masked_base_s=.02,masked_mask_sigma=3.,masked_dilate_ms=.2,
        despike_size=0,normalize=True,normalize_method='robust_sigma').replace(**changes)

def notebook_reference(raw,fs,cfg):
    filtered=raw.copy()
    for f in cfg.notch_freqs:
        b,a=iirnotch(f,Q=cfg.notch_q,fs=fs);filtered=filtfilt(b,a,filtered)
    def baseline(x,seconds):
        xs=x[::cfg.baseline_decim];w=int(seconds*fs/cfg.baseline_decim)
        if w%2==0:w+=1
        b=median_filter(xs,size=w,mode='reflect')
        return np.interp(np.arange(len(x)),np.arange(0,len(x),cfg.baseline_decim),b).astype(np.float32)
    rough=filtered-baseline(filtered,cfg.masked_rough_s)
    sigma=1.4826*np.median(abs(rough-np.median(rough)))
    mask=binary_dilation(rough-np.median(rough)<-cfg.masked_mask_sigma*sigma,
        iterations=max(1,int(cfg.masked_dilate_ms*1e-3*fs)))
    filled=filtered.copy();idx=np.arange(len(raw))
    if mask.any() and (~mask).sum()>2:filled[mask]=np.interp(idx[mask],idx[~mask],filtered[~mask])
    base=baseline(filled,cfg.masked_base_s)
    return filtered,base,(filtered-base).astype(np.float32)

def test_manual_preparation_matches_independent_notebook(source):
    path,counts,gain=source;cfg=config();record=prep.prepare_raw(path,0,'example',cfg)
    raw=counts[:,0].astype(np.float32)*np.float32(gain[0])
    filtered,base,detr=notebook_reference(raw,5000,cfg)
    np.testing.assert_array_equal(record.raw.astype(np.float32),raw)
    np.testing.assert_array_equal(record.filtered,filtered)
    np.testing.assert_array_equal(record.baseline,base)
    np.testing.assert_array_equal(record.detrended,detr)
    assert abs(record.detrended.min())>1
    assert record.provenance['normalization_applied'] is False
    assert record.provenance['raw_file']['sha256']
    assert record.metadata['instrument_origin_s']==3.5

def test_reader_precision_is_explicit(source):
    path,_,_=source
    a=prep.prepare_raw(path,0,'legacy',config(),reader_scaling='notebook_float32')
    b=prep.prepare_raw(path,0,'standard',config(),reader_scaling='standard')
    assert np.any(a.raw!=b.raw) and np.max(abs(a.raw-b.raw))<.0001
    assert np.all(a.raw<0) and np.all(b.raw<0)
    assert b.provenance['reader_scaling']=='standard'

def test_upward_export_reopens_without_second_inversion(source,tmp_path):
    path,_,_=source;record=prep.prepare_raw(path,0,'upward',config(),event_polarity=-1)
    trace,meta=prep.export_prepared(record,tmp_path/'export');reopened=load_prepared_recording(trace,meta)
    np.testing.assert_array_equal(reopened.raw,record.raw)
    np.testing.assert_array_equal(reopened.detrended,record.detrended)
    native=pd.read_csv(trace)
    np.testing.assert_array_equal(native.current_detr_pA.to_numpy(np.float32),-record.detrended)
    np.testing.assert_array_equal(native.baseline_pA.to_numpy(np.float32),record.baseline)
    assert json.loads(meta.read_text())['preparation_provenance']['raw_file']['sha256']

def test_truncated_source_export_reopens(source,tmp_path):
    # Regression: export_prepared() writes 'time_s' as the ORIGINAL, pre-truncation
    # source time (via source_indices), which is only zero-origin when nothing was
    # cut. load_prepared_recording() must validate the actual zero-origin, contiguous
    # clock ('retained_time_s'), or any recording prepared with keep_start_s/
    # keep_stop_s/exclude_s could never be reopened.
    from nanoscope.analysis.study_signal import SourceOptions
    path,_,_=source
    record=prep.prepare_raw(path,0,'truncated',config(),source_options=SourceOptions(keep_start_s=1.0))
    assert record.metadata['retained_ranges']!=[[0,9000,0,9000]]
    trace,meta=prep.export_prepared(record,tmp_path/'export-truncated')
    reopened=load_prepared_recording(trace,meta)
    np.testing.assert_array_equal(reopened.raw,record.raw)
    np.testing.assert_array_equal(reopened.detrended,record.detrended)

def test_invalid_input_is_refused(source):
    path,_,_=source
    for channel in (1,-1,2,True):
        with pytest.raises(ValueError):prep.prepare_raw(path,channel,'x',config())
    with pytest.raises(ValueError,match='Nyquist'):prep.prepare_raw(path,0,'x',config(notch_freqs=(3000.,)))
    for tag in ('../escape','x/y','','.hidden'):
        with pytest.raises(ValueError):prep.prepare_raw(path,0,tag,config())
    with pytest.raises(ValueError):prep.prepare_raw(path,0,'x',config(),event_polarity=0)

def test_changed_source_is_refused(source):
    path,_,_=source
    def change(fraction,message):
        if fraction>=.8:path.write_bytes(b'changed source during preparation')
    with pytest.raises(ValueError,match='changed during preparation'):
        prep.prepare_raw(path,0,'x',config(),progress=change)

def test_cancel_does_not_publish_partial_files(source,tmp_path):
    path,_,_=source
    with pytest.raises(OperationCancelled):prep.prepare_raw(path,0,'x',config(),cancel=lambda:True)
    record=prep.prepare_raw(path,0,'x',config());state={'stop':False}
    with pytest.raises(OperationCancelled):
        prep.export_prepared(record,tmp_path/'cancelled',cancel=lambda:state['stop'],
                             progress=lambda f,m:state.update(stop=True))
    assert list((tmp_path/'cancelled').iterdir())==[]

def test_export_never_overwrites(source,tmp_path):
    path,_,_=source;record=prep.prepare_raw(path,0,'x',config())
    out=tmp_path/'export';out.mkdir();meta=out/'x_metadata.json';meta.write_text('do not replace')
    with pytest.raises(FileExistsError):prep.export_prepared(record,out)
    assert meta.read_text()=='do not replace' and not (out/'x.csv.gz').exists()
    meta.unlink();trace,meta=prep.export_prepared(record,out);before=(trace.read_bytes(),meta.read_bytes())
    with pytest.raises(FileExistsError):prep.export_prepared(record,out)
    assert before==(trace.read_bytes(),meta.read_bytes())


# --- Event orientation: the events the signal detector finds each way, kept beside the other qc values (2026-11-30) ---------

FS_O=50000.
# kind -> (events, depth pA, dwell ms, slow drift pA left in the trace, share going the declared way or None)
ORIENTATION_KINDS={'clean':(20,(40.,300.),(.3,20.),0.,None),'drift':(30,(40.,300.),(.3,20.),40.,None),'few':(3,(40.,300.),(2.,20.),0.,None),
                   'many':(100,(40.,300.),(.3,20.),0.,None),'dense':(160,(40.,300.),(8.,24.),0.,None),'none':(0,(40.,300.),(.3,20.),0.,None),
                   'lowsnr':(20,(20.,20.),(3.,20.),0.,None),'both':(20,(40.,300.),(.3,20.),0.,.5)}
# What the check says on these traces when the orientation is declared WRONG (declared RIGHT it never says anything). Silent for
# too few events (3), none, events both ways about equally, and 'dense' (about 40 % of the recording inside events, more than
# ORIENTATION_MAX_COVER: the same trace as a pore blocked 60 % of the time). The 40 pA drift is left in the trace on purpose.
FIRES_WHEN_WRONG={'clean','drift','many','lowsnr'}


def orientation_trace(kind,events_up,seed=7,seconds=6.):
    """A baseline-subtracted trace in the source's own sign, 5 pA white noise; events go UP when `events_up`. For 'both', half the events go each way."""
    events,depth,dwell,drift,share=ORIENTATION_KINDS[kind]
    rng=np.random.default_rng(seed);n=int(seconds*FS_O);x=rng.normal(0,5.,n)
    if drift:
        t=np.arange(n)/FS_O;x+=drift*np.sin(2*np.pi*t/(seconds*.8))+.5*drift*t/seconds
    for k,slot in enumerate(np.linspace(.3*FS_O,n-.3*FS_O,events).astype(int) if events else []):
        width=max(8,int(round(np.exp(rng.uniform(np.log(dwell[0]*1e-3),np.log(dwell[1]*1e-3)))*FS_O)))
        start=min(int(slot+rng.integers(-300,300)),n-width-10);height=rng.uniform(*depth)
        way=(1. if events_up else -1.)*(1. if share is None or k%2==0 else -1.)
        x[start:start+width]+=way*height
    return x.astype(np.float32)


def orientation_counts(prepared):
    return prep._orientation_counts(prepared,FS_O,[[0,len(prepared),0,len(prepared)]])


@pytest.mark.parametrize('declared',[1,-1])
@pytest.mark.parametrize('events_up',[False,True],ids=['events down','events up'])
@pytest.mark.parametrize('kind',list(ORIENTATION_KINDS))
def test_orientation_check_threshold_table(kind,events_up,declared):
    # The prepared trace is the source in the declared orientation: events-down when the declaration is right.
    prepared=(declared*orientation_trace(kind,events_up)).astype(np.float32)
    counts=orientation_counts(prepared);found=prep.orientation_contradicted(counts)
    right=events_up==(declared==-1)
    if right:
        assert found is None,(kind,counts)   # a recording set right is never told otherwise
    elif kind in FIRES_WHEN_WRONG:
        assert found is not None and found[0]==counts['qc_signal_events_up'] and found[1]==counts['qc_signal_events_down'],(kind,counts)
    else:
        assert found is None,(kind,counts)   # in doubt, silent


def test_events_that_fill_the_recording_are_not_read_as_a_direction():
    # 'dense', wrongly declared, is far over the count and ratio lines: only the share of the recording inside the events keeps the check
    # silent. The same trace is a pore blocked about 60 % of the time with the orientation RIGHT, and nothing in it says which level is open.
    counts=orientation_counts(orientation_trace('dense',True))
    assert counts['qc_signal_events_up']>=50 and counts['qc_signal_events_down']==0
    assert counts['qc_signal_cover_up']>prep.ORIENTATION_MAX_COVER and prep.orientation_contradicted(counts) is None
    assert prep.orientation_contradicted({**counts,'qc_signal_cover_up':.05}) is not None   # the same counts over a sparse recording would speak


def test_orientation_counts_do_not_depend_on_where_the_trace_is_cut_into_pieces(monkeypatch):
    # Events away from the 60,000-sample seams of the pieces: the same events are found whole or in pieces.
    x=np.random.default_rng(3).normal(0,5.,300000)
    for start in range(10000,290000,30000):x[start:start+500]-=120.
    x=x.astype(np.float32);whole=orientation_counts(x)
    monkeypatch.setattr(prep,'_ORIENTATION_CHUNK',60000)
    assert orientation_counts(x)==whole and whole['qc_signal_events_down']==10 and whole['qc_signal_events_up']==0


def test_orientation_counts_search_each_retained_piece_and_need_noise():
    x=np.random.default_rng(4).normal(0,5.,100000);x[20000:20500]-=150.;x[70000:70500]-=150.;x=x.astype(np.float32)
    assert prep._orientation_counts(x,FS_O,[[0,50000,0,50000],[50000,100000,80000,130000]])['qc_signal_events_down']==2
    assert prep._orientation_counts(np.ones(100000,np.float32),FS_O,[[0,100000,0,100000]])=={}   # a constant trace has no noise to measure against


def test_orientation_is_contradicted_only_by_a_clear_majority_of_a_sparse_population():
    said=lambda down,up,cover=.01:prep.orientation_contradicted({'qc_signal_events_down':down,'qc_signal_events_up':up,'qc_signal_cover_up':cover})
    assert (prep.ORIENTATION_MIN_EVENTS,prep.ORIENTATION_RATIO,prep.ORIENTATION_MAX_COVER)==(10,5,.2)
    assert said(0,10)==(10,0) and said(2,10)==(10,2) and said(30,150)==(150,30) and said(0,5000)==(5000,0) and said(0,40,.2)==(40,0)
    assert said(0,9) is None and said(3,10) is None and said(30,149) is None and said(10,10) is None and said(40,0) is None and said(0,0) is None
    assert said(0,40,.2001) is None and said(0,40,.5) is None and said(0,40,float('nan')) is None   # events that fill the recording say nothing
    for metadata in ({},{'qc_signal_events_up':20},{'qc_signal_events_down':0},{'qc_signal_events_down':None,'qc_signal_events_up':20},
                     {'qc_signal_events_down':'x','qc_signal_events_up':20},{'event_polarity':1,'qc_mad_noise_pA':1.},
                     {'qc_signal_events_down':0,'qc_signal_events_up':20}):   # the last: counts without the share of the recording they cover
        assert prep.orientation_contradicted(metadata) is None   # no counts (an older preparation) is no contradiction


def reader_for(monkeypatch,x):
    counts=np.round(np.asarray(x,np.float64)/.05).astype(np.int16)[:,None]
    class Native:
        header={'signal_channels':np.rec.fromarrays([np.array([.05]),np.array([0.])],names=['gain','offset'])}
        def segment_count(self,block):return 1
        def get_analogsignal_chunk(self,*,i_start,i_stop,**kwargs):return counts[i_start:i_stop]
    class Reader:
        def probe(self):
            return SimpleNamespace(meta=SimpleNamespace(sample_rate_hz=FS_O,n_samples=len(counts),t0_s=0.,format_name='Axon ABF',notes=(),issues=(),
                channels=[SimpleNamespace(index=0,name='IN11',raw_units='pA')]))
        def _open_reader(self):return Native()
    monkeypatch.setattr(prep,'_reader',lambda p:Reader())


def masked(**changes):
    return MLPreprocessConfig(notch_enabled=False,baseline_method='masked_median',baseline_decim=50,masked_rough_s=.5,masked_base_s=.1,
        masked_mask_sigma=3.5,masked_dilate_ms=1.,despike_size=0,normalize=False).replace(**changes)


@pytest.mark.parametrize('baseline',['masked_median','none'])
@pytest.mark.parametrize('declared',[1,-1])
@pytest.mark.parametrize('events_up',[False,True],ids=['events down','events up'])
def test_prepare_stores_what_the_orientation_check_reads(tmp_path,monkeypatch,events_up,declared,baseline):
    path=tmp_path/'o.abf';path.write_bytes(b'ABF orientation');reader_for(monkeypatch,500.+orientation_trace('clean',events_up))
    config=masked() if baseline=='masked_median' else masked(baseline_method='none',baseline_decim=10)
    record=prep.prepare_raw(path,0,'o',config,event_polarity=declared);meta=record.metadata
    right=events_up==(declared==-1)
    assert meta['qc_signal_events_down' if right else 'qc_signal_events_up']>=14 and meta['qc_signal_events_up' if right else 'qc_signal_events_down']==0
    assert (prep.orientation_contradicted(meta) is None)==right
    assert isinstance(meta['qc_signal_events_up'],int) and isinstance(meta['qc_orientation_method'],str)
    assert 0<meta['qc_signal_cover_down' if right else 'qc_signal_cover_up']<.05 and meta['qc_signal_cover_up' if right else 'qc_signal_cover_down']==0.
    assert record.provenance['metadata']['qc_signal_events_up']==meta['qc_signal_events_up']
    # the counts sit beside the others, and the others are what they were
    quality=prep._quality(record.detrended,FS_O)
    assert {k:meta[k] for k in quality}==quality
    json.dumps(meta,allow_nan=False)   # exportable like the rest of the metadata


def test_the_orientation_counts_change_no_prepared_number(source):
    path,counts,gain=source;cfg=config();record=prep.prepare_raw(path,0,'example',cfg)
    raw=counts[:,0].astype(np.float32)*np.float32(gain[0]);filtered,base,detr=notebook_reference(raw,5000,cfg)
    for name,expected in (('filtered',filtered),('baseline',base),('detrended',detr)):np.testing.assert_array_equal(getattr(record,name),expected)
    new={'qc_signal_events_down','qc_signal_events_up','qc_signal_cover_down','qc_signal_cover_up','qc_orientation_method'}
    assert new<=record.metadata.keys() and record.metadata['qc_signal_events_up']==0 and record.metadata['qc_signal_events_down']>=1   # one plateau; the 30 ms blockade is mostly inside the 20 ms baseline window
    assert {'qc_mad_noise_pA','qc_open_pore_level_pA','qc_open_pore_drift_pA','qc_overshoot','qc_quiet_fraction','qc_method'}<=record.metadata.keys()
    assert record.provenance['metadata'] is record.metadata and record.provenance['normalization_applied'] is False
