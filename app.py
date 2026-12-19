"""Streamlit UI for the group's unified computer vision pipeline."""
import argparse
from pathlib import Path
import pandas as pd
import streamlit as st
from config import BASE_DIR, MEMBERS
from src.web_support import (DETECTORS, SEGMENTERS, READY, initialize, validate_upload,
                             run_analysis, boxes_preview, mask_preview)

st.set_page_config(page_title="Brain MRI Analysis", page_icon="🧠", layout="wide")
from src.classification import MODEL_REGISTRY
from src.fusion import FUSION_MODELS

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--preload-all', action='store_true')
options, _ = parser.parse_known_args()
FUSION_IDS = ('model_level', 'feature_level')
FUSION_NAMES = {'model_level': 'Model-level fusion · soft voting', 'feature_level': 'Feature-level fusion · HOG + EfficientNetB0'}
IMPROVED = [f'{m}_{f}' for m, f in FUSION_MODELS.items()]
ROOT = Path(BASE_DIR)


def model_label(key):
    member, assignment, filename, _ = MODEL_REGISTRY[key]
    return f'{member.title()} · A{assignment} · {filename}'


def format_confidence(r):
    if r.get('confidence') is not None:
        return f"{r['confidence']:.2%}"
    if r.get('decision_score') is not None:
        return f"Margin {r['decision_score']:.4f} (not probability)"
    return 'Unavailable'


def show_results(rgb, result):
    st.subheader('Analysis results')
    a, b, c = st.columns(3)
    a.metric('Individual models completed', f"{result['summary']['successful']}/{result['summary']['attempted']}")
    b.metric('Individual model failures', result['summary']['failed'])
    c.metric('Analysis time', f"{result['total_time_ms']/1000:.2f} s")
    if result['task_time_ms']:
        st.caption('Task timings: ' + ' · '.join(f'{k.title()} {v/1000:.2f} s' for k,v in result['task_time_ms'].items()))
    if result['classification'] or any(x.get('status') != 'not_requested' for x in result['fusion'].values()):
        st.markdown('### Classification & fusion')
        cols = st.columns(2)
        for col, key in zip(cols, FUSION_IDS):
            r = result['fusion'][key]
            with col:
                with st.container(border=True):
                    st.markdown(f"**{FUSION_NAMES[key]}**")
                    if r['status'] == 'ok':
                        st.metric(r['class_name'], format_confidence(r))
                        timing_label = 'Aggregation time' if key == 'model_level' else 'Inference time'
                        st.caption(f"{timing_label}: {r['inference_time_ms']:.2f} ms")
                        if key == 'model_level':
                            st.caption('Reuses the four classifier outputs; classifier inference is included in the classification task time.')
                    elif r['status'] == 'not_requested':
                        st.caption('Not selected')
                    else:
                        st.warning(r.get('error', r['status']))
        if result['classification']:
            st.markdown('**Member comparison**')
            rows = []
            for r in result['classification']:
                rows.append({'Member': r['member'].title(), 'Assignment': r.get('assignment'), 'Model': r.get('model'),
                             'Prediction': r.get('class_name', 'Failed'), 'Confidence / score': format_confidence(r),
                             'Inference (ms)': r.get('inference_time_ms'), 'Error': r.get('error', '')})
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption('Probabilities are model outputs, not clinically calibrated diagnostic confidence.')
    if result['detection']:
        st.markdown('### Object detection')
        for start in range(0, len(result['detection']), 2):
            for col, r in zip(st.columns(2), result['detection'][start:start+2]):
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{r['member'].title()} · {DETECTORS[r['member']]}**")
                        if r['status'] != 'ok':
                            st.error(r.get('error', 'Detection failed')); continue
                        st.image(boxes_preview(rgb, r['predictions']), use_container_width=True)
                        st.caption(f"{len(r['predictions'])} boxes · {r['inference_time_ms']:.2f} ms")
                        if r['predictions']:
                            st.dataframe(pd.DataFrame([{'Class':p['class_name'], 'Confidence':f"{p['confidence']:.2%}", 'Box (xyxy)':str([round(v,1) for v in p['box']])} for p in r['predictions']]), hide_index=True)
                        else: st.info('No boxes above the selected threshold.')
    if result['segmentation']:
        st.markdown('### Image segmentation')
        for start in range(0, len(result['segmentation']), 2):
            for col,r in zip(st.columns(2), result['segmentation'][start:start+2]):
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{r['member'].title()} · {SEGMENTERS[r['member']]}**")
                        if r['status'] != 'ok':
                            st.error(r.get('error', 'Segmentation failed')); continue
                        x,y = st.columns(2)
                        x.image(mask_preview(rgb,r['mask']),caption='Mask overlay',use_container_width=True)
                        y.image(r['mask']*255,caption='Binary mask',use_container_width=True,clamp=True)
                        st.caption(f"{r['inference_time_ms']:.2f} ms · {r['mask'].sum():,} positive pixels")


def about():
    st.header('About this project')
    st.write('CPCS432 · Artificial Intelligence II · Brain Tumor Analysis Using Computer Vision. Four members’ classification, detection and segmentation models are integrated into one application.')
    st.warning('Educational use only. Not for medical diagnosis or clinical decision-making.')
    st.subheader('Datasets')
    st.table(pd.DataFrame([
        {'Task':'A1 classification — Shada & Ayah', 'Dataset':'BDNeuro-MRI', 'Details':'Original train, validation and test splits; four source categories mapped to Tumor / No Tumor.'},
        {'Task':'A1 classification — Layan & Retaj', 'Dataset':'Br35H: Brain Tumor Detection 2020', 'Details':'3,000 labeled MRI images; binary classification.'},
        {'Task':'A2 classification', 'Dataset':'Br35H: Brain Tumor Detection 2020', 'Details':'3,000 images; 2,100 train, 450 validation, 450 test; shared 5-fold CV on 2,550 development images.'},
        {'Task':'A2 detection', 'Dataset':'MRI for Brain Tumor with Bounding Boxes', 'Details':'MRI images with annotated bounding boxes; original shared splits.'},
        {'Task':'A2 segmentation', 'Dataset':'LGG MRI Segmentation', 'Details':'MRI images with segmentation masks; original shared splits.'},
    ]))
    st.markdown(
        '**Dataset sources:** [BDNeuro-MRI](https://data.mendeley.com/datasets/zwr4ntf94j/9) · '
        '[Br35H](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection) · '
        '[MRI bounding boxes](https://www.kaggle.com/datasets/ahmedsorour1/mri-for-brain-tumor-with-bounding-boxes) · '
        '[LGG MRI](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)'
    )
    st.subheader('Model inventory')
    st.dataframe(pd.DataFrame([{'Member':m.title(),'Assignment':a,'Model':f,'Feature':k} for m,a,f,k in MODEL_REGISTRY.values()]),hide_index=True,use_container_width=True)
    st.table(pd.DataFrame([{'Member':m.title(),'Detection':DETECTORS[m],'Segmentation':SEGMENTERS[m]} for m in MEMBERS]))
    st.write('Model fusion: equally weighted mean of four improved classifier probabilities. Feature fusion: 26,244 HOG features + 1,280 frozen ImageNet EfficientNetB0 features, standardized and classified by logistic regression.')
    st.subheader('Measured test results')
    st.caption('Only results from the actual evaluation files are shown. Missing results are not inferred from single-image predictions.')
    tables = [('Feature fusion · Test metrics','results/fusion/feature_test_metrics.csv'),('Feature fusion · CV summary','results/fusion/feature_cv_summary.csv'),('Model fusion · Test metrics','results/fusion/model_test_metrics.csv'),('Model fusion · CV summary','results/fusion/model_cv_summary.csv'),('Group model results','results/about_model_results.csv')]
    for title, name in tables:
        st.markdown(f'**{title}**')
        path = ROOT / name
        if path.is_file():
            try:
                frame = pd.read_csv(path)
                for k in ('accuracy','precision','recall','f1','mean','std','mAP','mAP50_95','IoU','Dice','pixel_accuracy'):
                    if k in frame:
                        frame[k] = frame[k].map(lambda v: f'{v:.2%}' if pd.notna(v) and isinstance(v,(float,int)) else v)
                st.dataframe(frame,hide_index=True,use_container_width=True)
                if name == 'results/about_model_results.csv':
                    st.caption('Metrics are reported for their original held-out test sets. Blank cells denote unavailable or non-applicable metrics. Classification results across different datasets are not directly comparable.')
            except Exception as e: st.warning(f'Could not read {path.name}: {e}')
        else: st.caption('Awaiting verified evaluation results from the group.')


st.title('Brain MRI Analysis')
st.caption('Classification · Detection · Segmentation | CPCS432')
page = st.sidebar.radio('Navigation', ['Analyze MRI','About'])
# Full startup mode satisfies eager-loading when enough memory is available.
# Default mode starts with the four improved models and feature fusion, then
# initializes other selected models before their first inference.
if 'startup_complete' not in st.session_state:
    with st.status('Initializing model server...', expanded=True) as status:
        errors = initialize(list(MODEL_REGISTRY) if options.preload_all else IMPROVED,
                            list(MEMBERS) if options.preload_all else [], list(MEMBERS) if options.preload_all else [],
                            FUSION_IDS, notify=status.write)
        st.session_state.startup_errors = errors
        st.session_state.startup_complete = True
        status.update(label='Model server initialized' if not errors else 'Model server initialized with warnings', state='complete' if not errors else 'error', expanded=bool(errors))
if st.session_state.get('startup_errors'):
    with st.expander('Startup model warnings'):
        for err in st.session_state.startup_errors: st.warning(err)
st.sidebar.caption(f'{len(READY)} cached model pipelines · {"Full preload" if options.preload_all else "Low-memory startup"}')
st.sidebar.caption('Educational use only · Not for medical diagnosis')
if page == 'About':
    about()
    st.stop()
st.info('For education and research only. Upload anonymized MRI images; do not use this application for medical decisions.')
with st.sidebar:
    st.header('Analysis settings')
    tasks = st.multiselect('Tasks', ['Classification','Detection','Segmentation'], default=['Classification'])
    selected = st.multiselect('Classification models', list(MODEL_REGISTRY), default=IMPROVED, format_func=model_label) if 'Classification' in tasks else []
    fusion = st.multiselect('Fusion methods',FUSION_IDS,default=list(FUSION_IDS),format_func=lambda k:FUSION_NAMES[k]) if 'Classification' in tasks else []
    if 'model_level' in fusion: st.caption('Model fusion automatically includes all four improved A2 classifiers.')
    det = st.multiselect('Detection models',list(MEMBERS),default=['shada'],format_func=lambda m:f'{m.title()} · {DETECTORS[m]}') if 'Detection' in tasks else []
    seg = st.multiselect('Segmentation models',list(MEMBERS),default=['shada'],format_func=lambda m:f'{m.title()} · {SEGMENTERS[m]}') if 'Segmentation' in tasks else []
    threshold = st.slider('Detection threshold',0.0,1.0,0.25,0.05) if 'Detection' in tasks else 0.25
    st.caption('On limited RAM, choose a few models at a time. Restart the server to release cached models.')
left,right = st.columns([1,1])
with left:
    st.subheader('Upload MRI image')
    upload = st.file_uploader('JPEG, PNG, BMP or TIFF · up to 10 MB',type=['jpg','jpeg','png','bmp','tif','tiff'])
    valid = False
    if upload:
        data = upload.getvalue()
        try:
            rgb,_ = validate_upload(data)
            st.image(rgb,caption=f'Input · {rgb.shape[1]} × {rgb.shape[0]} px',use_container_width=True)
            valid = True
        except Exception as e: st.error(str(e))
with right:
    st.subheader('Selected analysis')
    st.write(f'{len(selected)} selected classifiers · {len(fusion)} fusion methods · {len(det)} detectors · {len(seg)} segmenters')
    st.caption('Models needed by soft voting are added automatically. Inference uses the saved weights without retraining.')
    run = st.button('Analyze image',type='primary',disabled=not valid or not any([selected,fusion,det,seg]))
if run:
    st.session_state.pop('analysis',None)
    with st.status('Preparing and analyzing image...',expanded=True) as status:
        try:
            errors = initialize(selected,det,seg,fusion,notify=status.write)
            for err in errors: status.write(f'Load warning: {err}')
            def progress(task,r):
                status.write(f"{task.title()} · {r.get('member','')} · {r.get('model','')} · {r['status']}")
            result = run_analysis(data,selected,det,seg,fusion,threshold,progress=progress)
            st.session_state.analysis = result
            st.session_state.analysis_key = (data,tuple(selected),tuple(det),tuple(seg),tuple(fusion),threshold)
            status.update(label='Analysis completed',state='complete',expanded=False)
        except Exception as e:
            status.update(label='Analysis failed',state='error')
            st.error(f'{type(e).__name__}: {e}')
if valid and 'analysis' in st.session_state and st.session_state.get('analysis_key') == (data,tuple(selected),tuple(det),tuple(seg),tuple(fusion),threshold):
    show_results(*st.session_state.analysis)
