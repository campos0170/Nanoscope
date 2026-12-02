"""Independent manual-stage controls, truthful drafts and owned worker lifetimes."""
from copy import deepcopy
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PySide6 import QtGui, QtWidgets
from pytestqt.exceptions import TimeoutError as SignalTimeout

from nanoscope.analysis import incubation_study
from nanoscope.analysis import manual_workspace as checkpoint
from nanoscope.analysis import manual_detection as detection
from nanoscope.analysis import study_review
from nanoscope.analysis.cancel import check_cancelled
from nanoscope.analysis.incubation_detection import RecordingAnalysis
from nanoscope.analysis.manual_preparation import RawPreparedRecording
from nanoscope.analysis.ml_preprocess import MLPreprocessConfig
from nanoscope.gui import manual_study_window as gui
from nanoscope.gui.worker_thread import drain_detached


@pytest.fixture
def window(qtbot):
    window=gui.ManualStudyWindow(); qtbot.addWidget(window)
    window.test_failures=[];window.operationFailed.connect(window.test_failures.append)
    yield window
    window.abort();drain_detached(3000)


def complete(qtbot,window,action):
    previous=len(window.test_failures)
    try:
        with qtbot.waitSignal(window.operationFinished,timeout=5000):
            assert action()
    except SignalTimeout:
        # A failed operation never finishes: say what the window reported, not only that 5 s passed.
        assert window.test_failures[previous:]==[]
        raise
    qtbot.waitUntil(lambda:not window.is_busy(),timeout=3000)
    assert window.test_failures[previous:]==[]


def add_sources(window,tmp_path,monkeypatch,qtbot,count=1):
    window.new_workspace(tmp_path/'workspace')
    paths=[]
    for i in range(count):
        p=tmp_path/f'source-{i}.abf';p.write_bytes(b'synthetic mock recording');paths.append(p)
    def inspect(path,**kwargs):
        return dict(path=str(path),channels=[dict(index=0,name='IN11',units='pA'),dict(index=1,name='IN14',units='mV')],
                    fs_hz=50000.,n_samples=1000,source=dict(path=str(path)),notes=[],issues=[])
    monkeypatch.setattr(gui.prep,'inspect_raw',inspect)
    complete(qtbot,window,lambda:window.add_raw(paths))
    return paths


def prepared(tag):
    raw=np.full(1000,-200.,np.float64);detr=np.zeros(1000,np.float32)
    detr[20:30]=-20;detr[60:70]=-1
    baseline=np.full(1000,-200.,np.float32)
    meta=dict(event_polarity=1,qc_mad_noise_pA=1.)
    return RawPreparedRecording(tag,raw,detr,50000.,.02,meta,
        dict(metadata=meta,event_polarity=1),raw+detr,baseline)


def catalog(tag):
    return pd.DataFrame(dict(event_id=[tag+':0',tag+':1'],start_idx=[20,60],end_idx=[29,69],
        onset_s=[20/50000,60/50000],end_s=[30/50000,70/50000],dwell_ms=[.2,.2],
        depth_peak_pA=[20.,1.],depth_sust_pA=[20.,1.],fracblock=[.1,.005],
        passes_gate=[True,False],accepted=[True,False]))


def measured(window):
    row=window.state['records'][0];p=prepared(row['tag']);row['prepared']=p
    row['inference']=detection.InferenceResult(np.zeros(1000,np.float32),{},dict(test_model=True))
    row['candidates']=catalog(row['tag']).drop(columns=['passes_gate','accepted'])
    row['analysis']=RecordingAnalysis(row['tag'],p.raw,p.detrended,p.fs_hz,p.duration_s,catalog(row['tag']),p.provenance)
    row['model_path']='model-A.keras';window.state['model_path']='model-A.keras'
    row.pop('drafts',None);window.state.pop('drafts',None);window.refresh()
    return row


def test_each_stage_is_explicit_and_never_calls_automated_recipe(window,tmp_path,monkeypatch,qtbot):
    calls=[];add_sources(window,tmp_path,monkeypatch,qtbot)
    monkeypatch.setattr(incubation_study,'run_study',lambda *a,**k:pytest.fail('manual controls called automated study'))
    def prepare(path,channel,tag,config,**kwargs):calls.append('prepare');return prepared(tag)
    def infer(recording,model,settings,**kwargs):
        calls.append('infer');return detection.InferenceResult(np.zeros(1000,np.float32),{},dict(model=model))
    def candidates(recording,inference,settings,**kwargs):calls.append('candidates');return catalog(recording.tag)
    def measure(recording,candidates,settings,**kwargs):
        calls.append('measure');return RecordingAnalysis(recording.tag,recording.raw,recording.detrended,
            recording.fs_hz,recording.duration_s,catalog(recording.tag),recording.provenance)
    monkeypatch.setattr(gui.prep,'prepare_raw',prepare);monkeypatch.setattr(gui.detect,'run_inference',infer)
    monkeypatch.setattr(gui.detect,'find_candidates',candidates);monkeypatch.setattr(gui.detect,'measure_candidates',measure)
    complete(qtbot,window,window.prepare_selected);assert calls==['prepare']
    window._model.setText(str(tmp_path/'student.keras'))
    complete(qtbot,window,window.run_inference);assert calls==['prepare','infer']
    complete(qtbot,window,window.find_candidates);assert calls==['prepare','infer','candidates']
    complete(qtbot,window,window.measure_candidates);assert calls==['prepare','infer','candidates','measure']
    saved=checkpoint.load_workspace(window.folder)
    assert len(saved['records'][0]['analysis'].catalog)==2
    assert saved['records'][0]['analysis'].catalog.accepted.sum()==1


def test_drafts_survive_selection_save_and_reopen(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot,count=2)
    window._prep_form.controls['masked_base_s'].setValue(.321)
    window._selector.setCurrentIndex(1)
    window._measure_form.controls['min_depth_sigma'].setValue(7)
    window._selector.setCurrentIndex(0)
    assert window._prep_form.controls['masked_base_s'].value()==.321
    assert 'preparation' in window._pending.text()
    complete(qtbot,window,window.save)
    complete(qtbot,window,lambda:window.open_workspace(window.folder))
    assert window._prep_form.controls['masked_base_s'].value()==.321
    window._selector.setCurrentIndex(1)
    assert window._measure_form.controls['min_depth_sigma'].value()==7
    assert window.state['records'][0]['preparation_settings']['masked_base_s']!=.321


def test_stamped_preparation_settings_pass_workspace_validation_and_stay_untouched(window,tmp_path,monkeypatch,qtbot):
    # 2026-11-11 (commit 8661d35): MLPreprocessConfig.to_dict() stamps its baseline policies into the
    # preparation settings every recording stores, and the open-time validator rebuilt them with the
    # constructor, which takes no stamp -- so no workspace that held a recording could be opened again.
    add_sources(window,tmp_path,monkeypatch,qtbot)
    stamped=deepcopy(window.state['records'][0]['preparation_settings'])
    masked=MLPreprocessConfig(notch_enabled=False,notch_freqs=(),baseline_method='masked_median',
                              baseline_decim=10,normalize=False).to_dict()
    assert 'baseline_sample_count_policy' in stamped and 'baseline_mask_noise_policy' in masked
    def validate(preparation):
        state=deepcopy(window.state);state['records'][0]['preparation_settings']=deepcopy(preparation)
        saved=gui._validated_workspace_state(state)['records'][0]['preparation_settings']
        assert state['records'][0]['preparation_settings']==preparation   # checked, never rewritten
        return saved
    unstamped={k:v for k,v in stamped.items() if not k.endswith('_policy')}   # what builds before 8661d35 wrote
    no_notch_freqs={k:v for k,v in stamped.items() if k!='notch_freqs'}   # left out: the constructor's default, no refusal
    for accepted in (stamped,masked,unstamped,no_notch_freqs):
        assert validate(accepted)==accepted
    # Every refusal is a ValueError that says what is wrong. An unknown setting is NAMED, and so is a notch_freqs
    # that is no list of numbers: from_dict turns it into floats before it can word a failure, so None reached the
    # window as "TypeError: 'NoneType' object is not iterable" and ['abc'] as "ValueError: could not convert
    # string to float: 'abc'", each without the setting's name.
    notch_said='Invalid saved preparation settings: notch_freqs must be a list of numbers.'
    for refused,said in (({**stamped,'baseline_sample_count_policy':'future-v9'},'future-v9'),
                         ({**masked,'baseline_mask_noise_policy':'future-v9'},'future-v9'),
                         ({**stamped,'not_a_setting':1},'unknown setting(s) not_a_setting'),
                         ({**stamped,'notch_q':-1},'notch_q'),
                         # the mask-noise stamp is saved with masked_median alone: on another method it is not a setting
                         ({**stamped,'baseline_mask_noise_policy':'global-mad-v1'},'unknown setting(s) baseline_mask_noise_policy'),
                         ({**stamped,'notch_freqs':None},notch_said),
                         ({**stamped,'notch_freqs':['abc']},notch_said),
                         (None,'Invalid saved preparation settings')):
        with pytest.raises(ValueError) as caught:validate(refused)
        assert said in str(caught.value),(refused,str(caught.value))


def test_a_bare_typeerror_out_of_the_preparation_reader_is_still_said_as_a_refusal(window,tmp_path,monkeypatch,qtbot):
    # The validator words notch_freqs itself; this is the net under that check, for any other TypeError that
    # leaves MLPreprocessConfig.from_dict: it is raised again as the ValueError the check promises.
    add_sources(window,tmp_path,monkeypatch,qtbot)
    def unreadable(cls,data): raise TypeError('cannot read these settings')
    monkeypatch.setattr(MLPreprocessConfig,'from_dict',classmethod(unreadable))
    with pytest.raises(ValueError,match=r'^Invalid saved preparation settings: cannot read these settings\.$'):
        gui._validated_workspace_state(deepcopy(window.state))


def saved_workspace(window,tmp_path,monkeypatch,qtbot,*,stamped,baseline='none',exclude='',details=None,preparation=None):
    # One measured recording with its review confirmed, saved to a folder of its own the way a build wrote it. Builds from
    # 2026-11-07 on (8661d35) stamp the baseline policies into the preparation settings; the builds before wrote asdict() with
    # notch_freqs as floats and nothing more. Every checkpoint of both also saved the form values as drafts. `exclude` is the
    # exclusion text (seconds) the recording was saved with, in its drafts too, exactly as that build wrote it; `details` and
    # `preparation` set recording details and preparation settings other than the defaults.
    add_sources(window,tmp_path,monkeypatch,qtbot);row=measured(window)
    config=MLPreprocessConfig(notch_enabled=False,notch_freqs=(),baseline_method=baseline,baseline_decim=10,normalize=False,**(preparation or {}))
    saved=config.to_dict()
    if not stamped:
        saved=asdict(config);saved['notch_freqs']=[float(f) for f in config.notch_freqs]
        assert saved=={k:v for k,v in config.to_dict().items() if not k.endswith('_policy')}
    row['preparation_settings']=saved;row['prepared'].provenance['preparation_config']=deepcopy(saved)
    row.update(details or {})
    if exclude:row['exclude_s']=exclude;row['prepared'].metadata['exclude_s']=gui.signal.SourceOptions(exclude_s=exclude).exclusions()
    row[study_review.REVIEW_KEY]=study_review.confirm_review(row)
    window.refresh();window._store_drafts()
    if exclude:row['drafts']['source']['exclude_s']=exclude
    folder=tmp_path/'saved-by-a-build';checkpoint.save_workspace(window.state,folder)
    return folder,saved,deepcopy(row[study_review.REVIEW_KEY])


def read_box(box):
    if isinstance(box,QtWidgets.QLineEdit):return box.text()
    if isinstance(box,QtWidgets.QComboBox):return box.currentData()
    return box.value()


def write_box(box,value):
    if isinstance(box,QtWidgets.QLineEdit):box.setText(value)
    elif isinstance(box,QtWidgets.QComboBox):box.setCurrentIndex(box.findData(value))
    else:box.setValue(value)


def test_preparation_settings_are_compared_without_their_policy_stamps():
    config=MLPreprocessConfig(notch_enabled=False,notch_freqs=(),baseline_method='masked_median',normalize=False)
    stamped=config.to_dict();bare=asdict(config);bare['notch_freqs']=list(bare['notch_freqs'])
    assert {'baseline_sample_count_policy','baseline_mask_noise_policy'}<=stamped.keys()-bare.keys()
    assert gui._same_preparation(stamped,bare) and gui._same_preparation(bare,stamped) and gui._same_preparation(stamped,stamped)
    assert not gui._same_preparation(stamped,{**bare,'masked_base_s':.3})
    assert not gui._same_preparation({**stamped,'despike_size':3},bare)
    assert not gui._same_preparation(stamped,{k:v for k,v in bare.items() if k!='notch_q'})   # a missing setting is not a missing stamp


@pytest.mark.parametrize('baseline',['none','masked_median'])
def test_old_workspace_opens_clean_and_its_review_stays_valid(window,tmp_path,monkeypatch,qtbot,baseline):
    # Found 2026-11-11: since 8661d35 (2026-11-07) to_dict() stamps the baseline policies into the preparation settings, so the
    # form's settings never equalled the unstamped ones an older build saved. That workspace opened with "Parameter drafts -
    # preparation" though nothing was edited, and Prepare, the only way out, drops the recording's inference, candidates and review.
    folder,saved,receipt=saved_workspace(window,tmp_path,monkeypatch,qtbot,stamped=False,baseline=baseline)
    before=(folder/'workspace.json').read_bytes()
    complete(qtbot,window,lambda:window.open_workspace(folder))
    row=window.state['records'][0]
    assert 'Parameter drafts' not in window._pending.text(),window._pending.text()
    assert gui.ManualStudyWindow._record_pending(row)==[]
    assert (folder/'workspace.json').read_bytes()==before and row['preparation_settings']==saved   # read, never migrated
    assert row[study_review.REVIEW_KEY]==receipt and study_review.review_is_current(row) and window._review_is_current(row)
    assert 'Review confirmed for these events.' in window._review_status.text()
    assert {'inference','candidates','analysis'}<=row.keys()


def test_old_workspace_is_not_refused_downstream_for_a_setting_nobody_edited(window,tmp_path,monkeypatch,qtbot):
    # The same comparison guards every stage after Prepare: the stage runs ask _prepared(), which said "Preparation settings have
    # changed", and the committed-records check refused features, clustering, mixture, comparisons and figures.
    folder,saved,receipt=saved_workspace(window,tmp_path,monkeypatch,qtbot,stamped=False)
    complete(qtbot,window,lambda:window.open_workspace(folder))
    index,row=window._prepared()
    assert index==0 and row['preparation_settings']==saved
    complete(qtbot,window,window.extract_features)
    assert window.state['features'].event_id.tolist()==[row['tag']+':0']
    row=window.state['records'][0]
    assert row['preparation_settings']==saved and study_review.review_is_current(row)


@pytest.mark.parametrize('stamped',[False,True],ids=['saved before 2026-11-07','saved since'])
@pytest.mark.parametrize('baseline',['none','masked_median'])
def test_a_real_preparation_edit_still_raises_the_note(window,tmp_path,monkeypatch,qtbot,stamped,baseline):
    folder,saved,receipt=saved_workspace(window,tmp_path,monkeypatch,qtbot,stamped=stamped,baseline=baseline)
    complete(qtbot,window,lambda:window.open_workspace(folder))
    assert 'Parameter drafts' not in window._pending.text()
    controls=window._prep_form.controls
    for key,value in (('masked_base_s',.321),('baseline_decim',25),('despike_size',3),('notch_q',20.),('notch_freqs','50, 100'),
                      ('baseline_method','robust_median' if baseline=='none' else 'none')):
        original=read_box(controls[key]);write_box(controls[key],value)
        assert 'Parameter drafts — recording_1: preparation.' in window._pending.text(),key
        assert gui.ManualStudyWindow._record_pending(window.state['records'][0])==['preparation'],key
        with pytest.raises(ValueError,match='Preparation settings have changed'):window._prepared()
        assert window.extract_features() is False and 'recording_1: preparation' in window._status.text(),key
        write_box(controls[key],original)
        assert 'Parameter drafts' not in window._pending.text(),key   # put back: nothing is edited
        window._prepared()
    window.restore_settings()
    assert 'Parameter drafts' not in window._pending.text()


def test_saving_an_old_workspace_again_neither_migrates_it_nor_brings_the_note_back(window,tmp_path,monkeypatch,qtbot):
    folder,saved,receipt=saved_workspace(window,tmp_path,monkeypatch,qtbot,stamped=False)
    complete(qtbot,window,lambda:window.open_workspace(folder))
    complete(qtbot,window,window.save)
    on_disk=checkpoint.load_workspace(folder)['records'][0]
    assert on_disk['preparation_settings']==saved and on_disk[study_review.REVIEW_KEY]==receipt   # a save writes what was read
    assert on_disk['drafts']['preparation']['masked_base_s']==saved['masked_base_s']
    complete(qtbot,window,lambda:window.open_workspace(folder))
    row=window.state['records'][0]
    assert 'Parameter drafts' not in window._pending.text() and row['preparation_settings']==saved
    assert study_review.review_is_current(row) and window._review_is_current(row)


def test_an_edit_to_another_stage_of_an_old_workspace_names_that_stage_alone(window,tmp_path,monkeypatch,qtbot):
    folder,saved,receipt=saved_workspace(window,tmp_path,monkeypatch,qtbot,stamped=False)
    complete(qtbot,window,lambda:window.open_workspace(folder))
    tag=window.state['records'][0]['tag']
    comparison=gui.compare.ComparisonResult(pd.DataFrame({'tag':[tag]}),pd.DataFrame({'n':[1]}),{},{})
    features=pd.DataFrame({'tag':[tag],'depth_pA':[20.]})
    window.state.update(comparison=comparison,features=features,clustering=(features,{}),mixture=(features,None,{}),mixture_tag=tag)
    window.refresh()
    assert 'Parameter drafts' not in window._pending.text()
    for named,box,value in (
            (tag+': recording details',window._source_form.controls['pore_diameter_nm'],2.),
            (tag+': inference',window._inference_form.controls['clip_sigma'],31.),
            (tag+': decode',window._decode_form.controls['enter'],.5),
            (tag+': measurement',window._measure_form.controls['min_depth_sigma'],9.),
            (tag+': model',window._model,'other-model.keras'),
            ('study details',window._study_details_form.controls['name'],'Another study'),
            ('comparisons',window._comparison_form.controls['n_blocks'],21),
            ('pooled clustering',window._cluster_form.controls['kmeans_k'],4),
            ('mixture',window._mixture_form.controls['cv_folds'],6)):
        original=read_box(box);write_box(box,value)
        assert f'Parameter drafts — {named}.' in window._pending.text(),(named,window._pending.text())
        write_box(box,original)
        assert 'Parameter drafts' not in window._pending.text(),named
    # the signal-detection route skips the model stages but not preparation, and names its own detector
    window.state['records'][0].update(event_input='schmitt',measurement_method='schmitt',schmitt_settings=asdict(gui.signal.SchmittSettings()))
    window.refresh()
    assert 'Parameter drafts' not in window._pending.text()
    box=window._schmitt_form.controls['enter_sigma'];original=box.value();box.setValue(original+1)
    assert f'Parameter drafts — {tag}: signal detection.' in window._pending.text()
    box.setValue(original)
    assert 'Parameter drafts' not in window._pending.text()


# The exclusion list is saved as seconds text and shown as ms text. Left: what a person typed in seconds, as builds before
# 2026-11-07 saved it; right: what the box shows for it.
EXCLUSIONS=(('0.5:0.7','500:700'),('12.345:12.9','12345:12900'),('0.1:0.2; 0.3:0.4','100:200; 300:400'),('0.0003:0.0007','0.3:0.7'))
# Left: what builds since saved for the same intervals typed in ms (right): x * .001 printed with 17 digits.
DRIFTED=(('0.5:0.70000000000000007','500:700'),('0.5:0.70000000000000018','500:700'),('12.345000000000001:12.9','12345:12900'),
         ('0.10000000000000001:0.20000000000000001; 0.29999999999999999:0.40000000000000002','100:200; 300:400'),
         ('0.00029999999999999997:0.00069999999999999999','0.3:0.7'))


def test_exclusion_texts_are_compared_as_numbers_in_the_order_written():
    same=gui._same_exclusions
    for saved,draft in (('0.5:0.7','0.5:0.70000000000000007'),('0.5:0.7',' 0.50 : 7e-1 '),('0.1:0.2; 0.3:0.4','0.1:0.2;0.3:0.4;'),('',' '),
                        ('0.5:0.7','0.5:0.7000000000001')):   # 1.4e-13 apart in relative terms: the rounding digits of a few passes
        assert same(saved,draft) and same(draft,saved),(saved,draft)
    for saved,draft in (('0.5:0.7','0.5:0.700000000001'),   # 1.4e-12 apart: past the tolerance
                        ('0.5:0.7','0.5:0.7000001'),('0.5:0.7','0.51:0.7'),('0.5:0.7','0.5:0.7; 0.8:0.9'),('0.1:0.2; 0.3:0.4','0.1:0.2'),
                        ('0.5:0.7',''),('','0.5:0.7'),('0.1:0.2; 0.3:0.4','0.3:0.4; 0.1:0.2'),('0.1:0.2; 0.3:0.4','0.1:0.3; 0.2:0.4'),
                        ('0.5:0.7','0.7:0.5'),('0.5:0.7','0.5:abc'),('0.5:0.7','0.5:'),(None,'0.5:0.7')):
        assert not same(saved,draft),(saved,draft)
    assert same('0.5:abc','0.5:abc') and not same('0.5:abc','0.5:abd')   # text that holds no intervals: the same text, or nothing


@pytest.mark.parametrize('text,shown',EXCLUSIONS)
def test_old_workspace_with_exclusions_opens_clean_and_saves_them_unchanged(window,tmp_path,monkeypatch,qtbot,text,shown):
    # 8661d35 showed the exclusion text in ms and gave it back as x * .001 printed with 17 digits, so '0.5:0.7' came back as
    # '0.5:0.70000000000000007' and the form never equalled the saved text: the note named "recording details", the check in
    # front of every stage run refused, and each Save wrote the next drift into the drafts.
    folder,saved,receipt=saved_workspace(window,tmp_path,monkeypatch,qtbot,stamped=False,exclude=text)
    before=(folder/'workspace.json').read_bytes()
    complete(qtbot,window,lambda:window.open_workspace(folder))
    row=window.state['records'][0]
    assert 'Parameter drafts' not in window._pending.text(),window._pending.text()
    assert gui.ManualStudyWindow._record_pending(row)==[]
    assert window._prepared()[0]==0 and window._check_committed_records() is None
    assert (folder/'workspace.json').read_bytes()==before and row['exclude_s']==text   # read, never migrated
    assert window._source_form.controls['exclude_s'].text()==shown   # what the box shows is what a person would have typed
    assert study_review.review_is_current(row) and window._review_is_current(row)
    for _ in range(10):   # a fixed point: the box gives back the text it was given
        window._store_drafts();assert window.state['records'][0]['drafts']['source']['exclude_s']==text
    for _ in range(10):   # and so does every Save: the tenth writes what the first did
        complete(qtbot,window,window.save)
        on_disk=checkpoint.load_workspace(folder)['records'][0]
        assert on_disk['exclude_s']==text and on_disk['drafts']['source']['exclude_s']==text
        assert on_disk[study_review.REVIEW_KEY]==receipt and 'Parameter drafts' not in window._pending.text(),window._pending.text()
    complete(qtbot,window,lambda:window.open_workspace(folder))
    row=window.state['records'][0]
    assert 'Parameter drafts' not in window._pending.text() and row['exclude_s']==text
    assert study_review.review_is_current(row) and window._review_is_current(row)


@pytest.mark.parametrize('text,shown',EXCLUSIONS)
def test_applying_an_old_workspaces_untouched_exclusions_drops_nothing(window,tmp_path,monkeypatch,qtbot,text,shown):
    # Apply compares the form's exclusion text with the saved text to decide whether the source changed. Text that did not survive
    # the ms round trip made an Apply of an untouched form a "change": it dropped the prepared recording, its detections and its review.
    folder,saved,receipt=saved_workspace(window,tmp_path,monkeypatch,qtbot,stamped=False,exclude=text)
    complete(qtbot,window,lambda:window.open_workspace(folder))
    analysis=window.state['records'][0]['analysis']
    complete(qtbot,window,window.apply_recording_details)
    row=window.state['records'][0]
    assert row['analysis'] is analysis and row['exclude_s']==text and row[study_review.REVIEW_KEY]==receipt
    assert study_review.review_is_current(row) and 'Parameter drafts' not in window._pending.text()


@pytest.mark.parametrize('drifted,shown',DRIFTED)
def test_exclusions_drifted_by_builds_since_2026_11_07_open_clean_and_apply_changes_nothing(window,tmp_path,monkeypatch,qtbot,drifted,shown):
    # Builds since 2026-11-07 already saved the drifted text of intervals typed in ms, so the comparison is of the intervals,
    # not of text. The review fingerprint hashes the text: the saved text must never be rewritten for the same intervals.
    folder,saved,receipt=saved_workspace(window,tmp_path,monkeypatch,qtbot,stamped=True,exclude=drifted)
    complete(qtbot,window,lambda:window.open_workspace(folder))
    row=window.state['records'][0];analysis=row['analysis']
    assert 'Parameter drafts' not in window._pending.text(),window._pending.text()
    assert window._prepared()[0]==0 and window._check_committed_records() is None
    assert row['exclude_s']==drifted and window._source_form.controls['exclude_s'].text()==shown   # no rounding digits in the box
    assert study_review.review_is_current(row) and window._review_is_current(row)
    complete(qtbot,window,window.apply_recording_details)   # nothing edited: nothing changes
    row=window.state['records'][0]
    assert row['analysis'] is analysis and row['exclude_s']==drifted and study_review.review_is_current(row)
    window._source_form.controls['comparison_only'].setChecked(True)   # a detail that is no part of the review's evidence
    complete(qtbot,window,window.apply_recording_details)
    row=window.state['records'][0]
    assert row['comparison_only'] is True and row['analysis'] is analysis
    assert row['exclude_s']==drifted and study_review.review_is_current(row)   # same intervals: the saved text is kept
    complete(qtbot,window,window.save)
    complete(qtbot,window,lambda:window.open_workspace(folder))
    row=window.state['records'][0]
    assert 'Parameter drafts' not in window._pending.text() and row['exclude_s']==drifted
    assert study_review.review_is_current(row) and window._review_is_current(row)


def test_the_review_fingerprint_hashes_the_exclusion_text_so_saved_text_is_never_rewritten(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot);row=measured(window)
    row['exclude_s']='0.5:0.7';clean=study_review.review_fingerprint(row)
    row['exclude_s']='0.5:0.70000000000000007';drifted=study_review.review_fingerprint(row)
    assert clean!=drifted   # the same intervals to one ulp, yet a different receipt


@pytest.mark.parametrize('text,edits,retyped',[
    ('0.1:0.2; 0.3:0.4',('100:201; 300:400','101:200; 300:400','100:200; 300:400; 500:600','100:200','100:300; 200:400','200:100; 300:400',
                         '300:400; 100:200','','100:abc; 300:400','100:200; 300:'),('100.0:200.00; 3e2:400',' 100 : 200 ;300:400;')),
    ('0.5:0.70000000000000007',('500:701','501:700','500:700; 800:900','','700:500'),('500.0:700.000','5e2:7e2')),
    ('',('100:200','100:abc','1:2;3:'),('   ',))],ids=['two intervals','drifted','none'])
def test_a_real_edit_of_the_exclusion_list_still_raises_the_note(window,tmp_path,monkeypatch,qtbot,text,edits,retyped):
    folder,saved,receipt=saved_workspace(window,tmp_path,monkeypatch,qtbot,stamped=False,exclude=text)
    complete(qtbot,window,lambda:window.open_workspace(folder))
    box=window._source_form.controls['exclude_s'];shown=box.text()
    assert 'Parameter drafts' not in window._pending.text()
    for typed in edits:   # a bound, an interval more or fewer, bounds swapped, the list cleared, a blank or half-typed token
        box.setText(typed)
        assert 'Parameter drafts — recording_1: recording details.' in window._pending.text(),typed
        assert gui.ManualStudyWindow._record_pending(window.state['records'][0])==['recording details'],typed
        with pytest.raises(ValueError,match='Recording details changed'):window._prepared()
        box.setText(shown)
        assert 'Parameter drafts' not in window._pending.text(),typed
    for typed in retyped:   # the same numbers in another notation are no edit
        box.setText(typed)
        assert 'Parameter drafts' not in window._pending.text(),typed
        assert window._prepared()[0]==0
        box.setText(shown)


@pytest.mark.parametrize('text,floats',[('0.5:0.7',[(0.5,0.7)]),('0.5:0.70000000000000007',[(0.5,0.7000000000000001)])],ids=['typed','drifted'])
def test_the_exclusions_that_reach_prepare_are_the_saved_text_read_as_floats(window,tmp_path,monkeypatch,qtbot,text,floats):
    # Prepare is handed the recording's saved text, never the box's: the floats an unchanged workspace has always given it.
    folder,saved,receipt=saved_workspace(window,tmp_path,monkeypatch,qtbot,stamped=False,exclude=text)
    complete(qtbot,window,lambda:window.open_workspace(folder))
    handed=[]
    def prepare(path,channel,tag,config,**kwargs):handed.append(kwargs['source_options']);return prepared(tag)
    monkeypatch.setattr(gui.prep,'prepare_raw',prepare)
    complete(qtbot,window,window.prepare_selected)
    assert [options.exclusions() for options in handed]==[floats]
    assert window.state['records'][0]['exclude_s']==text


def test_applying_a_real_exclusion_edit_still_drops_the_results_and_retyping_the_same_numbers_keeps_them(window,tmp_path,monkeypatch,qtbot):
    folder,saved,receipt=saved_workspace(window,tmp_path,monkeypatch,qtbot,stamped=False,exclude='0.5:0.7')
    complete(qtbot,window,lambda:window.open_workspace(folder))
    analysis=window.state['records'][0]['analysis'];box=window._source_form.controls['exclude_s']
    box.setText('500.0:700.000')   # the same numbers: no edit, so nothing is dropped and the saved text stays
    complete(qtbot,window,window.apply_recording_details)
    row=window.state['records'][0]
    assert row['analysis'] is analysis and row['exclude_s']=='0.5:0.7' and study_review.review_is_current(row)
    box.setText('500:701')   # a bound moved: the prepared recording, its detections and its review no longer describe the source
    complete(qtbot,window,window.apply_recording_details)
    row=window.state['records'][0]
    assert row['exclude_s']=='0.5:0.701' and not {'prepared','inference','candidates','analysis',study_review.REVIEW_KEY}&row.keys()


@pytest.mark.parametrize('typed,seconds',[('700:900','0.7:0.9'),('500:700','0.5:0.7'),('0.3:0.7','0.0003:0.0007'),('12345:12900','12.345:12.9'),
                                          ('100:200; 300:400','0.1:0.2; 0.3:0.4')])
def test_a_typed_exclusion_is_saved_as_the_decimal_typed_and_survives_save_and_reopen(window,tmp_path,monkeypatch,qtbot,typed,seconds):
    # What reaches Prepare is the saved text read as floats: for typed text it is now the nearest double to what was typed (the
    # text used to parse up to one ulp above it, which for a start bound on a sample time left that sample out).
    add_sources(window,tmp_path,monkeypatch,qtbot)
    box=window._source_form.controls['exclude_s'];box.setText(typed)
    complete(qtbot,window,window.apply_recording_details)
    row=window.state['records'][0]
    assert row['exclude_s']==seconds and box.text()==typed
    assert (gui.signal.SourceOptions(exclude_s=row['exclude_s']).exclusions()
            ==[tuple(float(Decimal(x)/1000) for x in part.split(':')) for part in typed.split(';')])
    for _ in range(3):
        complete(qtbot,window,window.save)
        complete(qtbot,window,lambda:window.open_workspace(window.folder))
        assert window.state['records'][0]['exclude_s']==seconds and window._source_form.controls['exclude_s'].text()==typed
        assert 'Parameter drafts' not in window._pending.text()


def test_numeric_seconds_fields_of_an_old_workspace_open_clean(window,tmp_path,monkeypatch,qtbot):
    # keep_start_s, keep_stop_s and the preparation and measurement windows are spin boxes that hold the number itself, not
    # text converted back and forth: they never had the exclusion list's problem. Ordinary decimals, as old builds saved them.
    details=dict(keep_start_s=.000123,keep_stop_s=.0187,measurement_settings=asdict(detection.MeasurementSettings(i0_block_s=.125,i0_window_s=7.5)))
    folder,saved,receipt=saved_workspace(window,tmp_path,monkeypatch,qtbot,stamped=False,baseline='masked_median',details=details,
        preparation=dict(masked_rough_s=.25,masked_base_s=.125,baseline_window_s=.75))
    complete(qtbot,window,lambda:window.open_workspace(folder))
    assert 'Parameter drafts' not in window._pending.text(),window._pending.text()
    assert window._prepared()[0]==0 and window._check_committed_records() is None
    for form,key,value in ((window._source_form,'keep_start_s',.000123),(window._source_form,'keep_stop_s',.0187),
                           (window._prep_form,'masked_rough_s',.25),(window._prep_form,'masked_base_s',.125),(window._prep_form,'baseline_window_s',.75),
                           (window._measure_form,'i0_block_s',.125),(window._measure_form,'i0_window_s',7.5)):
        for _ in range(3):assert form.values()[key]==value,key   # the box gives back the number it was given
    for _ in range(3):complete(qtbot,window,window.save)
    complete(qtbot,window,lambda:window.open_workspace(folder))
    row=window.state['records'][0]
    assert 'Parameter drafts' not in window._pending.text() and study_review.review_is_current(row)
    assert (row['keep_start_s'],row['keep_stop_s'])==(.000123,.0187)


@pytest.mark.parametrize('seconds,shown,back',[('0.0003','0.3','0.0003'),('0.5','500','0.5'),('12.345','12345','12.345'),
                                               ('0.00029999999999999997','0.3','0.0003')])
def test_a_seconds_text_field_shows_and_gives_back_the_digits_it_was_given(qtbot,seconds,shown,back):
    # The single-number side of the same conversion. No form declares a text field for seconds today (the manual forms' are spin
    # boxes, and the four seconds settings of the Acid forms are floats), so this pins the path for the first one that does.
    form=gui._Form([('masked_base_s','Mask: baseline window (s)',str,'')]);qtbot.addWidget(form)
    form.set_value('masked_base_s',seconds)
    assert form.controls['masked_base_s'].text()==shown
    assert form.values()['masked_base_s']==back


def test_pending_source_and_upstream_inference_cannot_run_downstream(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot);measured(window)
    monkeypatch.setattr(gui.prep,'prepare_raw',lambda *a,**k:pytest.fail('unapplied source settings started prep'))
    window._source_form.controls['channel'].setValue(2)
    assert not window.prepare_selected()
    assert 'Apply recording details' in window._status.text()
    window.restore_settings()
    window._inference_form.controls['clip_sigma'].setValue(31)
    assert not window.measure_candidates()
    assert 'Inference settings' in window._status.text()
    window.restore_settings()
    window._measure_form.controls['min_depth_sigma'].setValue(9)
    with pytest.raises(ValueError,match='changed recording stages'):window._analyses()


def test_selecting_record_restores_its_model_identity(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot,count=2);measured(window)
    window.state['records'][1]['model_path']='model-B.keras'
    window._selector.setCurrentIndex(1);assert window._model.text()=='model-B.keras'
    window._selector.setCurrentIndex(0);assert window._model.text()=='model-A.keras'


def test_review_and_figure_render_preserve_automatic_gate_decisions(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot);row=measured(window);tag=row['tag']
    complete(qtbot,window,lambda:window._review([tag+':1'],True))
    updated=window.state['records'][0]['analysis'].catalog
    assert updated.passes_gate.tolist()==[True,False]
    assert updated.accepted.tolist()==[True,True]
    observed=[]
    def render(analysis,accepted,folder,**kwargs):
        observed.append((analysis.catalog.passes_gate.tolist(),len(accepted)));return []
    monkeypatch.setattr(gui.figures,'recording_figures',render)
    complete(qtbot,window,window.render_figures)
    assert observed==[([True,False],2)]
    saved=checkpoint.load_workspace(window.folder)['records'][0]['analysis'].catalog
    assert saved.passes_gate.tolist()==[True,False] and saved.accepted.tolist()==[True,True]


def test_cancel_keeps_previous_checkpoint_and_ownership_until_acknowledged(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot)
    entered=threading.Event();release=threading.Event();folder=window.folder
    def compute(progress,cancel):
        entered.set();release.wait(3);check_cancelled(cancel);return 'unexpected'
    try:
        assert window._stage('Slow operation',compute,lambda state,result:state.update(unexpected=result))
        qtbot.waitUntil(entered.is_set,timeout=2000)
        window.cancel();assert window.is_busy() and not window._toolbar.isEnabled()
        assert not window.open_workspace(folder)
        with qtbot.waitSignal(window.operationCancelled,timeout=4000):release.set()
        qtbot.waitUntil(lambda:not window.is_busy(),timeout=3000)
        assert 'unexpected' not in checkpoint.load_workspace(folder)
        complete(qtbot,window,lambda:window.open_workspace(folder))
        assert len(window.state['records'])==1
    finally:release.set()


def test_closing_discards_late_result_and_reopens_previous_checkpoint(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot)
    entered=threading.Event();release=threading.Event();folder=window.folder
    def compute(progress,cancel):entered.set();release.wait(3);return 'late result'
    try:
        assert window._stage('Slow close',compute,lambda state,result:state.update(late=result))
        qtbot.waitUntil(entered.is_set,timeout=2000);window.close();release.set()
        qtbot.waitUntil(lambda:not window.is_busy(),timeout=4000)
        assert 'late' not in checkpoint.load_workspace(folder)
        complete(qtbot,window,lambda:window.open_workspace(folder))
        assert 'late' not in window.state
    finally:release.set()


def test_invalidated_figures_and_old_event_titles_are_cleared(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot);row=measured(window)
    image=QtGui.QImage(10,10,QtGui.QImage.Format_RGB32);image.fill(QtGui.QColor('red'))
    path=window.folder/'old-figure.png';assert image.save(str(path))
    window.state['figures']=[path];window.refresh();window.show_figure(0)
    assert len(window._figure.scene().items())==1
    window._trace.setTitle('previous event title');window.preview_trace()
    assert window._trace.plotItem.titleLabel.text!='previous event title'
    monkeypatch.setattr(gui.prep,'prepare_raw',lambda *a,**kwargs:prepared(row['tag']))
    complete(qtbot,window,window.prepare_selected)
    assert window.state['figures']==[] and window._figure.scene().items()==[]
    window.state['records']=[];window.refresh()
    assert window._trace.listDataItems()==[] and window._source_info.text()==''


def test_renderers_receive_committed_custom_settings_and_refuse_changed_drafts(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot);measured(window)
    comparison_settings=gui.compare.ComparisonSettings(n_blocks=7,n_boot=50)
    cluster_settings=gui.compare.ClusterSettings(kmeans_k=4,with_tsne=False)
    window.state['comparison']=gui.compare.ComparisonResult(pd.DataFrame(),pd.DataFrame(),{},dict(test=True))
    window.state['comparison_settings']=asdict(comparison_settings)
    window.state['clustering']=(pd.DataFrame({'PC1':[1.],'PC2':[2.],'kmeans4':[0]}),{})
    window.state['cluster_settings']=asdict(cluster_settings)
    window.state.pop('drafts',None);window.refresh()
    observed=[]
    def comparison(*args,settings,**kwargs):observed.append(('comparison',settings.n_blocks,settings.n_boot));return []
    def clustering(*args,settings,**kwargs):observed.append(('clustering',settings.kmeans_k));return []
    monkeypatch.setattr(gui.figures,'comparison_figures',comparison)
    monkeypatch.setattr(gui.figures,'clustering_figures',clustering)
    window._figure_group.setCurrentIndex(1);complete(qtbot,window,window.render_figures)
    window._figure_group.setCurrentIndex(2);complete(qtbot,window,window.render_figures)
    assert observed==[('comparison',7,50),('clustering',4)]
    window._cluster_form.controls['kmeans_k'].setValue(5)
    assert not window.render_figures()
    assert 'Clustering settings changed' in window._status.text()
    assert observed==[('comparison',7,50),('clustering',4)]


@pytest.mark.parametrize('failure_stage',['second_write','second_publication'])
def test_paired_event_export_rolls_back_on_second_output_failure(tmp_path,monkeypatch,failure_stage):
    output=tmp_path/'export';output.mkdir();frame=catalog('sample')
    if failure_stage=='second_write':
        # 2026-11-11 (commit 8661d35): tables are written through write_staged, so to_csv gets a
        # hidden temporary beside the target ('.sample_accepted.csv.saving-<pid>-<hex>.csv'), never
        # the '..._accepted.csv' name. The fake finds the table by name inside that, and fails
        # after the bytes exist (a write that dies half way), which the folder must not keep.
        real=pd.DataFrame.to_csv
        def fail(self,path,*args,**kwargs):
            if '_accepted.csv' in Path(path).name:
                real(self,path,*args,**kwargs)
                raise OSError('simulated second output write failure')
            return real(self,path,*args,**kwargs)
        monkeypatch.setattr(pd.DataFrame,'to_csv',fail)
    else:
        real=gui.os.link
        def fail(source,target,*args,**kwargs):
            if Path(target).name.endswith('_accepted.csv'):raise OSError('simulated second output publication failure')
            return real(source,target,*args,**kwargs)
        monkeypatch.setattr(gui.os,'link',fail)
    with pytest.raises(OSError,match='simulated second output'):
        gui._export_event_tables(frame,'sample',output)
    assert list(output.iterdir())==[]


@pytest.mark.parametrize('suffix',['candidates','accepted'])
def test_paired_event_export_preserves_existing_either_output(tmp_path,suffix):
    target=tmp_path/f'sample_{suffix}.csv';target.write_text('existing result')
    with pytest.raises(FileExistsError):gui._export_event_tables(catalog('sample'),'sample',tmp_path)
    assert target.read_text()=='existing result'
    assert list(tmp_path.iterdir())==[target]


def test_paired_event_export_preserves_racing_writer(tmp_path,monkeypatch):
    real=gui.os.link
    def racing(source,target,*args,**kwargs):
        if Path(target).name.endswith('_accepted.csv'):Path(target).write_text('independent writer')
        return real(source,target,*args,**kwargs)
    monkeypatch.setattr(gui.os,'link',racing)
    with pytest.raises(FileExistsError):gui._export_event_tables(catalog('sample'),'sample',tmp_path)
    assert not (tmp_path/'sample_candidates.csv').exists()
    assert (tmp_path/'sample_accepted.csv').read_text()=='independent writer'
    assert len(list(tmp_path.iterdir()))==1


def test_paired_event_export_cancel_between_publications_rolls_back(tmp_path,monkeypatch):
    from nanoscope.analysis.cancel import OperationCancelled
    cancelled=threading.Event();real=gui.os.link
    def first_link(source,target,*args,**kwargs):
        result=real(source,target,*args,**kwargs);cancelled.set();return result
    monkeypatch.setattr(gui.os,'link',first_link)
    with pytest.raises(OperationCancelled):
        gui._export_event_tables(catalog('sample'),'sample',tmp_path,cancel=cancelled.is_set)
    assert list(tmp_path.iterdir())==[]


def failed(qtbot,window,action):
    with qtbot.waitSignal(window.operationFailed,timeout=5000):
        assert action()
    qtbot.waitUntil(lambda:not window.is_busy(),timeout=3000)


def test_add_remove_add_allocates_unique_ids_and_focuses_selected_trace(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot,count=2)
    complete(qtbot,window,window.remove_recording)
    survivor_id=window.state['records'][0]['recording_id']
    extra=tmp_path/'extra.abf';extra.write_bytes(b'new synthetic source')
    complete(qtbot,window,lambda:window.add_raw([extra]))
    rows=window.state['records']
    assert len({r['tag'] for r in rows})==len({r['recording_id'] for r in rows})==2
    assert rows[0]['recording_id']==survivor_id
    for ordinal,row in enumerate(rows):
        row['prepared']=prepared(row['tag']);row['prepared'].detrended[20:30]=-20*(ordinal+1)
        row['candidates']=catalog(row['tag'])
    window.refresh();window._selector.setCurrentIndex(1);window.show_candidates()
    window._focus_event(window._table_model.index(0,0))
    assert window._trace.listDataItems()[0].yData.min()==-40
    complete(qtbot,window,window.save)
    assert len({r['tag'] for r in checkpoint.load_workspace(window.folder)['records']})==2


def test_ambiguous_event_identity_is_refused_and_old_trace_cleared(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot,count=2);measured(window)
    window.show_candidates();window._focus_event(window._table_model.index(0,0))
    assert window._trace.listDataItems()
    window.state['records'][1]['tag']=window.state['records'][0]['tag']
    assert window._focus_event(window._table_model.index(0,0)) is False
    assert 'Duplicate recording tag' in window._status.text()
    assert not window._trace.listDataItems() and window._trace.plotItem.titleLabel.text==''


def test_unchanged_source_apply_preserves_results_but_changed_conditions_invalidate(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot);row=measured(window)
    comparison=gui.compare.ComparisonResult(pd.DataFrame({'tag':[row['tag']]}),pd.DataFrame({'n':[1]}),{}, {})
    features=pd.DataFrame({'tag':[row['tag']],'depth_pA':[20.]})
    window.state.update(comparison=comparison,features=features,clustering=(features,{}),mixture=(features,None,{}),mixture_tag=row['tag'])
    image=QtGui.QImage(10,10,QtGui.QImage.Format_RGB32);image.fill(QtGui.QColor('red'))
    path=window.folder/'saved-figure.png';assert image.save(str(path));window.state['figures']=[path]
    window.refresh();record_id=row['recording_id'];analysis=row['analysis']
    complete(qtbot,window,window.apply_recording_details)
    assert window.state['comparison'] is comparison and window.state['features'] is features
    assert window.state['clustering'] is not None and window.state['mixture'] is not None and window.state['figures']==[path]
    saved=checkpoint.load_workspace(window.folder)
    assert saved['clustering'] is not None and saved['mixture'] is not None and saved['figures']==[path]
    window._source_form.controls['incubation_h'].setValue(5)
    complete(qtbot,window,window.apply_recording_details)
    assert all(window.state[k] is None for k in ('comparison','features','clustering','mixture'))
    assert window.state['figures']==[] and window.state['records'][0]['analysis'] is analysis
    assert window.state['records'][0]['recording_id']==record_id


def test_incubation_is_shown_typed_and_stored_in_hours(window,tmp_path,monkeypatch,qtbot):
    # Hours are what the recording's incubation is stored in and what a person measures it in: typing 18
    # means 18 h (it once meant 18 ms), and the saved workspace holds the same number as before.
    add_sources(window,tmp_path,monkeypatch,qtbot)
    box=window._source_form.controls['incubation_h']
    assert type(box) is QtWidgets.QDoubleSpinBox and not box.suffix()
    assert box.accessibleName()=='Incubation (h)'
    box.lineEdit().setText('18');box.interpretText()
    assert box.value()==18.
    complete(qtbot,window,window.apply_recording_details)
    assert window.state['records'][0]['incubation_h']==18.
    complete(qtbot,window,window.save)
    assert checkpoint.load_workspace(window.folder)['records'][0]['incubation_h']==18.
    complete(qtbot,window,lambda:window.open_workspace(window.folder))
    reopened=window._source_form.controls['incubation_h']
    assert reopened.value()==18. and float(reopened.text())==18.


@pytest.mark.parametrize('damage',['empty_state','duplicate_tag','invalid_source','display_failure'])
def test_failed_open_preserves_active_workspace_revision_and_unsaved_drafts(window,tmp_path,monkeypatch,qtbot,damage):
    add_sources(window,tmp_path,monkeypatch,qtbot,count=2);measured(window)
    window.show_candidates();window._prep_form.controls['masked_base_s'].setValue(.432)
    old_state,old_folder,old_revision=window.state,window.folder,window._revision
    incoming=tmp_path/'bad-workspace';state=gui._copy_state(window.state)
    if damage=='empty_state':state={}
    elif damage=='duplicate_tag':state['records'][1]['tag']=state['records'][0]['tag']
    elif damage=='invalid_source':state['records'][1]['source_info']=None
    checkpoint.save_workspace(state,incoming)
    if damage=='display_failure':
        real=window.refresh
        def refresh(**kwargs):
            if window.folder==incoming:raise RuntimeError('simulated display failure')
            return real(**kwargs)
        monkeypatch.setattr(window,'refresh',refresh)
    failed(qtbot,window,lambda:window.open_workspace(incoming))
    assert window.state is old_state and window.folder==old_folder and window._revision==old_revision
    assert window._prep_form.controls['masked_base_s'].value()==.432
    assert 'previous workspace' in window._status.text()
    assert not window._loading
    complete(qtbot,window,window.save)
    assert checkpoint.load_workspace(old_folder)['records'][0]['drafts']['preparation']['masked_base_s']==.432


def test_stale_session_preserves_newer_review_and_keeps_local_drafts(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot);row=measured(window)
    complete(qtbot,window,window.save)
    other=gui.ManualStudyWindow();qtbot.addWidget(other)
    other.test_failures=[];other.operationFailed.connect(other.test_failures.append)
    try:
        complete(qtbot,other,lambda:other.open_workspace(window.folder))
        revision=other._revision
        other._prep_form.controls['masked_base_s'].setValue(.456)
        complete(qtbot,window,lambda:window._review([row['tag']+':0'],False))
        current=(window.folder/'workspace.json').read_bytes()
        failed(qtbot,other,other.save)
        assert (window.folder/'workspace.json').read_bytes()==current
        assert other._revision==revision and other._prep_form.controls['masked_base_s'].value()==.456
        assert other.state['records'][0]['analysis'].catalog.accepted.tolist()==[True,False]
        assert checkpoint.load_workspace(window.folder)['records'][0]['analysis'].catalog.accepted.tolist()==[False,False]
        assert 'another session' in other._status.text() and 'drafts remain' in other._status.text()
        complete(qtbot,other,lambda:other.open_workspace(window.folder))
        assert other._revision==window._revision
        complete(qtbot,other,other.save)
    finally:other.abort();drain_detached(3000)


def test_saved_result_display_failure_keeps_published_revision_and_recovers_on_open(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot)
    window._prep_form.controls['masked_base_s'].setValue(.482)
    previous=window._revision
    with monkeypatch.context() as patch:
        def refresh(**kwargs):
            window._loading=True
            raise RuntimeError('simulated rendering failure after publication')
        patch.setattr(window,'refresh',refresh)
        failed(qtbot,window,window.save)
    assert window._revision!=previous and window._revision==checkpoint.workspace_revision(window.folder)
    assert not window._loading and 'Reopen the workspace' in window._status.text()
    complete(qtbot,window,lambda:window.open_workspace(window.folder))
    assert window._prep_form.controls['masked_base_s'].value()==.482
    complete(qtbot,window,window.save)


def _saved_quantification():
    from nanoscope.analysis.subpop_gmm import PCSelection,SubpopFit,FractionCI,SubpopQuantification
    selection=PCSelection(4,2,-1.,np.array([[-3.,-2.],[-2.,-1.],[-4.,-3.]]),(2,4,6),(1,2),2,0,1)
    fit=SubpopFit(pd.Series([0,1]),np.eye(2),np.ones(2),1.,1.,np.array([[0.],[1.]]),np.array([[0.],[1.]]),
        np.array([.6,.4]),{0:1,1:1},1,2,np.arange(2),np.ones(1),bic={1:7.,2:5.},bic_k=2)
    ci=FractionCI(np.array([.4,.2]),np.array([.8,.6]),np.array([[.6,.4],[.5,.5]]),2,2,0)
    table=pd.DataFrame(dict(subpop=[0,1],n=[1,1],fraction=[.5,.5],rate_per_s=[50.,50.],frac_lo95=[.4,.2],frac_hi95=[.8,.6]))
    return SubpopQuantification(selection,fit,ci,table,pd.DataFrame([[1,0],[0,1]]),('depth_pA',),2)


@pytest.mark.parametrize('view',['clustering','Assignments','Population quantification','Cross-validation grid','Mixture-weight bootstrap','BIC ladder','Exploratory crosstab'])
def test_saved_population_tables_redisplay_after_save_and_open_without_fitting(window,tmp_path,monkeypatch,qtbot,view):
    add_sources(window,tmp_path,monkeypatch,qtbot);row=measured(window)
    assignments=catalog(row['tag']).assign(tag=row['tag'],subpop=[0,1],kmeans3=[0,1])
    window.state.update(features=assignments,clustering=(assignments,{}),mixture=(assignments,_saved_quantification(),{}),mixture_tag=row['tag'])
    window.refresh()
    monkeypatch.setattr(gui.compare,'cluster_features',lambda *a,**k:pytest.fail('redisplay reran clustering'))
    monkeypatch.setattr(gui.compare,'fit_mixture',lambda *a,**k:pytest.fail('redisplay reran mixture'))
    def show():
        if view=='clustering':window.show_clustering()
        else:window._mixture_table.setCurrentText(view);window.show_mixture()
    show();expected=window._table_model.frame.copy()
    assert not expected.empty
    if view=='Population quantification':
        assert expected.mixture_weight.tolist()==[.6,.4]
        assert expected.assigned_event_fraction.tolist()==[.5,.5]
    elif view=='Cross-validation grid':assert expected.n_pcs.tolist()==[2,4,6]
    elif view=='Exploratory crosstab':assert expected.subpopulation.tolist()==[0,1]
    complete(qtbot,window,window.save)
    pd.testing.assert_frame_equal(window._table_model.frame,expected)
    assert window._results.currentWidget() is window._table
    complete(qtbot,window,lambda:window.open_workspace(window.folder));show()
    pd.testing.assert_frame_equal(window._table_model.frame,expected)


def test_unprepared_selection_clears_previous_trace_title(window,tmp_path,monkeypatch,qtbot):
    add_sources(window,tmp_path,monkeypatch,qtbot,count=2);measured(window)
    assert window._trace.plotItem.titleLabel.text
    window._selector.setCurrentIndex(1)
    assert window._trace.plotItem.titleLabel.text=='' and not window._trace.listDataItems()


def test_new_workspace_allows_finder_metadata_but_refuses_user_files(window,tmp_path):
    folder=tmp_path/'finder';folder.mkdir();(folder/'.DS_Store').write_bytes(b'Finder metadata')
    assert window.new_workspace(folder)
    (folder/'.DS_Store').write_bytes(b'Finder metadata changed')
    assert checkpoint.load_workspace(folder)['records']==[]
    other=tmp_path/'not-empty';other.mkdir();(other/'notes.txt').write_text('keep')
    with pytest.raises(ValueError,match='empty folder'):window.new_workspace(other)
    assert (other/'notes.txt').read_text()=='keep' and window.folder==folder


@pytest.mark.parametrize('polarity,version,invalidated',[(1,None,False),(-1,None,True),(-1,2,False)])
def test_open_old_upward_features_requires_reextraction_without_changing_disk(window,tmp_path,monkeypatch,qtbot,polarity,version,invalidated):
    add_sources(window,tmp_path,monkeypatch,qtbot);row=measured(window)
    row['event_polarity']=polarity;row['analysis'].provenance['event_polarity']=polarity
    row['prepared'].metadata['event_polarity']=polarity;row.pop('recording_id')
    assignments=pd.DataFrame({'tag':[row['tag']],'depth_pA':[20.]})
    if version is not None:assignments.attrs['methods']={'feature_orientation_version':version}
    window.state.update(features=assignments,clustering=(assignments,{}),mixture=(assignments,None,{}),mixture_tag=row['tag'])
    folder=tmp_path/'legacy';checkpoint.save_workspace(window.state,folder)
    before=(folder/'workspace.json').read_bytes()
    complete(qtbot,window,lambda:window.open_workspace(folder))
    assert (folder/'workspace.json').read_bytes()==before
    assert bool(window.state['records'][0]['recording_id'])
    assert (window.state['features'] is None)==invalidated
    assert (window.state['clustering'] is None)==invalidated and (window.state['mixture'] is None)==invalidated
    assert window.state['records'][0]['analysis'].catalog.accepted.tolist()==[True,False]
    if invalidated:assert 'Extract waveform features again' in window._pending.text()


# --- Event orientation: events that run against it are said at once (2026-11-30, finding MS1 of the up-going-events round) ---

def synthetic_source(tmp_path,monkeypatch,*,up,events=24,seconds=4.,seed=5,stray=0):
    # A recording on a fake ABF reader: 500 pA open pore, 5 pA noise, square events of 100-190 pA that go UP in the source file
    # when `up` and DOWN when not, and `stray` more between them that go the other way. Prepare and the signal detector run on it
    # exactly as they run on a file.
    fs=50000.;n=int(seconds*fs);x=500.+np.random.default_rng(seed).normal(0,5.,n)
    starts=np.linspace(.25*fs,n-.25*fs,events).astype(int) if events else []
    for k,start in enumerate(starts):
        x[start:start+int(fs*(.002+.0005*(k%5)))]+=(1 if up else -1)*(100.+10*(k%10))
    for k in range(stray):
        start=(starts[2*k+1]+starts[2*k+2])//2;x[start:start+100]+=(-1 if up else 1)*150.
    counts=np.round(x/.05).astype(np.int16)[:,None]
    class Native:
        header={'signal_channels':np.rec.fromarrays([np.array([.05]),np.array([0.])],names=['gain','offset'])}
        def segment_count(self,block):return 1
        def get_analogsignal_chunk(self,*,i_start,i_stop,**kwargs):return counts[i_start:i_stop]
    class Reader:
        def probe(self):
            return SimpleNamespace(meta=SimpleNamespace(sample_rate_hz=fs,n_samples=n,t0_s=0.,format_name='Axon ABF',notes=(),issues=(),
                channels=[SimpleNamespace(index=0,name='IN11',raw_units='pA')]))
        def _open_reader(self):return Native()
    monkeypatch.setattr(gui.prep,'_reader',lambda p:Reader())
    path=tmp_path/'synthetic.abf';path.write_bytes(b'ABF synthetic source');return path


def prepare_synthetic(window,tmp_path,monkeypatch,qtbot,*,up,declared=1,**kwargs):
    window.new_workspace(tmp_path/'workspace')
    complete(qtbot,window,lambda:window.add_raw([synthetic_source(tmp_path,monkeypatch,up=up,**kwargs)]))
    window._prep_form.set_values(dict(baseline_method='masked_median',masked_rough_s=.5,masked_base_s=.1,baseline_decim=50,masked_mask_sigma=3.5,masked_dilate_ms=1.))
    if declared!=1:
        write_box(window._source_form.controls['event_polarity'],declared);complete(qtbot,window,window.apply_recording_details)
    complete(qtbot,window,window.prepare_selected)
    return window.state['records'][0]


DOWNWARD_NOTE=("The events appear to run upward in the source file, but Event orientation is 'Downward in source'. If the events go up in the "
               "source file, set Event orientation to 'Upward in source', apply recording details and prepare again.")
UPWARD_NOTE=("The events appear to run downward in the source file, but Event orientation is 'Upward in source'. If the events go down in the "
             "source file, set Event orientation to 'Downward in source', apply recording details and prepare again.")


def test_the_event_orientation_choices_and_default_are_unchanged(window):
    box=window._source_form.controls['event_polarity']
    assert [(box.itemText(i),box.itemData(i)) for i in range(box.count())]==[('Downward in source',1),('Upward in source',-1)]
    assert box.currentData()==1 and window._orientation_label.isHidden()


def test_prepare_says_so_when_the_events_run_upward_but_the_orientation_is_downward(window,tmp_path,monkeypatch,qtbot):
    row=prepare_synthetic(window,tmp_path,monkeypatch,qtbot,up=True)
    meta=row['prepared'].metadata
    assert meta['event_polarity']==1 and meta['qc_signal_events_up']>=20 and meta['qc_signal_events_down']==0
    note=window._orientation_label
    assert not note.isHidden() and note.text().startswith(DOWNWARD_NOTE)
    assert note.text().endswith(f"(The signal detector at its default settings finds {meta['qc_signal_events_up']} upward and 0 downward events.)")
    assert note.text() in window._status.text()   # in the line Prepare ends on, with nothing opened
    # and again at the moment the user is most puzzled: the search finds nothing
    complete(qtbot,window,window.run_signal_detection)
    assert len(window.state['records'][0]['candidates'])==0
    assert 'No candidate events were found. '+note.text() in window._status.text() and not note.isHidden()


def test_prepare_says_so_when_the_events_run_downward_but_the_orientation_is_upward(window,tmp_path,monkeypatch,qtbot):
    row=prepare_synthetic(window,tmp_path,monkeypatch,qtbot,up=False,declared=-1)
    meta=row['prepared'].metadata
    assert meta['event_polarity']==-1 and meta['qc_signal_events_up']>=20 and meta['qc_signal_events_down']==0   # counts are in the prepared (events-down) frame
    note=window._orientation_label
    assert not note.isHidden() and note.text().startswith(UPWARD_NOTE)
    assert note.text().endswith(f"(The signal detector at its default settings finds {meta['qc_signal_events_up']} downward and 0 upward events.)")
    assert note.text() in window._status.text()
    complete(qtbot,window,window.run_signal_detection)
    assert 'No candidate events were found. '+note.text() in window._status.text()


def test_a_model_route_search_that_finds_nothing_says_it_too(window,tmp_path,monkeypatch,qtbot):
    prepare_synthetic(window,tmp_path,monkeypatch,qtbot,up=True)
    note=window._orientation_label.text();assert note
    monkeypatch.setattr(gui.detect,'run_inference',lambda recording,model,settings,**kw:detection.InferenceResult(np.zeros(len(recording.detrended),np.float32),{},dict(model=model)))
    monkeypatch.setattr(gui.detect,'find_candidates',lambda recording,inference,settings,**kw:pd.DataFrame({'start_idx':np.array([],int),'end_idx':np.array([],int)}))
    window._model.setText(str(tmp_path/'student.keras'))
    complete(qtbot,window,window.run_inference)
    assert 'appear to run' not in window._status.text()   # only the two moments that matter carry it: Prepare, and a search that found nothing
    complete(qtbot,window,window.find_candidates)
    assert len(window.state['records'][0]['candidates'])==0
    assert 'No candidate events were found. '+note in window._status.text()


@pytest.mark.parametrize('up,declared',[(False,1),(True,-1)],ids=['down, declared downward','up, declared upward'])
def test_a_recording_set_right_is_never_told_otherwise(window,tmp_path,monkeypatch,qtbot,up,declared):
    prepare_synthetic(window,tmp_path,monkeypatch,qtbot,up=up,declared=declared)
    assert window._orientation_label.isHidden() and 'appear to run' not in window._status.text()
    complete(qtbot,window,window.run_signal_detection)
    assert len(window.state['records'][0]['candidates'])>=20
    assert window._orientation_label.isHidden() and 'appear to run' not in window._status.text()


@pytest.mark.parametrize('declared',[1,-1])
def test_a_recording_without_events_is_told_nothing_about_orientation(window,tmp_path,monkeypatch,qtbot,declared):
    prepare_synthetic(window,tmp_path,monkeypatch,qtbot,up=True,declared=declared,events=0)
    assert window._orientation_label.isHidden() and 'appear to run' not in window._status.text()
    complete(qtbot,window,window.run_signal_detection)
    assert len(window.state['records'][0]['candidates'])==0
    assert window._orientation_label.isHidden() and 'appear to run' not in window._status.text() and 'No candidate events' not in window._status.text()


def test_the_note_names_a_fix_that_works_and_goes_with_the_prepared_data(window,tmp_path,monkeypatch,qtbot):
    prepare_synthetic(window,tmp_path,monkeypatch,qtbot,up=True)
    assert not window._orientation_label.isHidden()
    write_box(window._source_form.controls['event_polarity'],-1);complete(qtbot,window,window.apply_recording_details)
    assert 'prepared' not in window.state['records'][0] and window._orientation_label.isHidden()   # the prepared trace is gone, so is its note
    complete(qtbot,window,window.prepare_selected)
    assert window._orientation_label.isHidden() and 'appear to run' not in window._status.text()
    complete(qtbot,window,window.run_signal_detection)
    assert len(window.state['records'][0]['candidates'])>=20


def test_the_note_survives_saving_and_reopening_and_the_saved_review_stays_current(window,tmp_path,monkeypatch,qtbot):
    prepare_synthetic(window,tmp_path,monkeypatch,qtbot,up=True,stray=2)   # two events the other way do not hide it, and give the review something to confirm
    complete(qtbot,window,window.run_signal_detection)
    assert len(window.state['records'][0]['candidates'])==2
    shown=window._orientation_label.text()
    assert shown.endswith('upward and 2 downward events.)')
    complete(qtbot,window,window.confirm_event_review)
    assert window._review_is_current(window.state['records'][0])
    complete(qtbot,window,window.save)
    complete(qtbot,window,lambda:window.open_workspace(window.folder))
    row=window.state['records'][0]
    assert not window._orientation_label.isHidden() and window._orientation_label.text()==shown
    assert row['prepared'].metadata['qc_signal_events_up']>=20 and window._review_is_current(row)


@pytest.mark.parametrize('baseline',['none','masked_median'])
def test_a_workspace_without_the_counts_opens_clean_and_its_review_stays_current(window,tmp_path,monkeypatch,qtbot,baseline):
    # Saved by build 46.45.9 or by the round before this one: a prepared recording holds no qc_signal_events_* counts. It opens with no
    # note and no error, its workspace file is left as it was, and the review it saved is still current.
    folder,saved,receipt=saved_workspace(window,tmp_path,monkeypatch,qtbot,stamped=True,baseline=baseline)
    assert not any(key.startswith(('qc_signal','qc_orientation')) for key in window.state['records'][0]['prepared'].metadata)
    before=(folder/'workspace.json').read_bytes()
    complete(qtbot,window,lambda:window.open_workspace(folder))
    row=window.state['records'][0]
    assert window._orientation_label.isHidden() and window._orientation_label.text()=='' and 'appear to run' not in window._status.text()
    assert (folder/'workspace.json').read_bytes()==before and row[study_review.REVIEW_KEY]==receipt
    assert study_review.review_is_current(row) and window._review_is_current(row)


def test_a_workspace_prepared_before_the_counts_existed_says_nothing_even_when_its_events_run_against_the_orientation(window,tmp_path,monkeypatch,qtbot):
    # No evidence is not a contradiction: an older recording is not guessed at, it says what it always said until it is prepared again.
    row=prepare_synthetic(window,tmp_path,monkeypatch,qtbot,up=True)
    assert not window._orientation_label.isHidden()
    for target in (row['prepared'].metadata,row['prepared'].provenance['metadata']):
        for key in ('qc_signal_events_down','qc_signal_events_up','qc_signal_cover_down','qc_signal_cover_up','qc_orientation_method'):target.pop(key,None)
    complete(qtbot,window,window.save)
    complete(qtbot,window,lambda:window.open_workspace(window.folder))
    assert window._orientation_label.isHidden()
    complete(qtbot,window,window.run_signal_detection)
    assert 'appear to run' not in window._status.text() and 'No candidate events' not in window._status.text()
