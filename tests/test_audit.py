import json

import numpy as np
import pytest

import physiotrace as pt
from physiotrace.synthetic import make_observational, make_paired


def observational(**kwargs):
    data = make_observational(n=2_000, dim=16, seed=11, **{k: v for k, v in kwargs.items()})
    return pt.audit_observational_crossfit(
        data.embeddings, data.y, data.u, folds=data.folds, clusters=data.clusters, n_bootstrap=200, n_random=30
    )


def test_observational_shortcut_is_detected_and_remedy_certified():
    report = observational()
    assert report.verdict == pt.Verdict.REMEDY_CERTIFIED
    assert report.G > 0.05 and report.G_ci[0] > 0
    assert abs(report.G_after) < 0.01
    assert report.decision.random_controls_beaten == 30


def test_observational_without_association_returns_no_reliance():
    report = observational(odds_ratio=1.0)
    assert report.verdict == pt.Verdict.NO_RELIANCE
    assert report.recover["conditional_accessibility_auroc"] > 0.9  # decodable, yet not relied on


def test_observational_entangled_component_is_refused():
    report = observational(entangled=True)
    assert report.verdict == pt.Verdict.REMEDY_NOT_CERTIFIED
    assert report.decision.specific and not report.decision.safe
    assert report.utility_change < -report.delta


def test_single_train_test_split_via_test_folds():
    data = make_observational(n=1_500, dim=12, seed=3)
    folds = (data.folds == 0).astype(int)  # 1 = test
    report = pt.audit_observational_crossfit(
        data.embeddings, data.y, data.u, folds=folds, clusters=data.clusters, test_folds=[1], n_bootstrap=100, n_random=10
    )
    assert len(report.details["folds"]) == 1
    assert report.verdict == pt.Verdict.REMEDY_CERTIFIED


def test_paired_audit_certifies_safe_view_removal():
    train, val, test = make_paired(n_records=600, dim=16, seed=4)
    report = pt.audit_paired(train, test, val=val, n_bootstrap=200)
    assert report.verdict == pt.Verdict.REMEDY_CERTIFIED
    assert report.details["flip_rate_exposed"] > report.details["flip_rate_control"]
    assert report.recover["lpi_bits"] > 0


def test_paired_audit_without_view_signal_returns_no_reliance():
    train, val, test = make_paired(n_records=600, dim=16, view_strength=0.0, seed=4)
    report = pt.audit_paired(train, test, val=val, n_bootstrap=200, compute_lpi=False)
    assert report.verdict == pt.Verdict.NO_RELIANCE


def test_report_serializes_and_summarizes():
    report = observational()
    json.dumps(report.to_dict())
    text = report.summary()
    assert "verdict: reliance, remedy certified" in text and "Verify" in text


def test_paired_audit_requires_val_or_fixed_c():
    train, _, test = make_paired(n_records=300, dim=8, seed=1)
    with pytest.raises(ValueError, match="val"):
        pt.audit_paired(train, test, n_bootstrap=0)
    report = pt.audit_paired(train, test, C=1.0, n_bootstrap=0, compute_lpi=False)
    assert np.isnan(report.G_ci[0])


def test_report_remedy_is_the_audited_removal_and_works_on_raw_embeddings():
    data = make_observational(n=3_000, dim=12, seed=31)
    shift = 5.0  # uncentred embeddings: a removal applied without the audit's standardization would move every row
    train, test = data.train_test()
    train = pt.Split(train.embeddings + shift, train.y, train.u, train.clusters)
    test = pt.Split(test.embeddings + shift, test.y, test.u, test.clusters)
    report = pt.audit_observational(train, test, n_bootstrap=200)
    assert report.verdict is pt.Verdict.REMEDY_CERTIFIED
    assert "report.remedy.apply" in report.summary()

    cleaned_train, cleaned_test = report.remedy.apply(train.embeddings), report.remedy.apply(test.embeddings)
    assert np.allclose(cleaned_train.mean(axis=0), train.embeddings.mean(axis=0), atol=1e-8)  # no offset
    assert np.allclose(report.remedy.apply(test.embeddings[0]), cleaned_test[0])  # one vector is one record
    after = pt.audit_observational(
        pt.Split(cleaned_train, train.y, train.u, train.clusters), pt.Split(cleaned_test, test.y, test.u, test.clusters),
        n_bootstrap=200,
    )
    assert after.verdict is pt.Verdict.NO_RELIANCE and abs(after.G) < 0.01

    refit = pt.observational_remedy(train.embeddings, train.y, train.u)
    assert np.allclose(refit.apply(test.embeddings), cleaned_test)


def test_crossfit_has_no_single_remedy_and_paired_has_one():
    data = make_observational(n=2_000, dim=12, seed=32)
    crossfit = pt.audit_observational_crossfit(
        data.embeddings, data.y, data.u, folds=data.folds, clusters=data.clusters, n_bootstrap=100
    )
    assert crossfit.remedy is None
    train, val, test = make_paired(n_records=300, dim=8, seed=1)
    paired = pt.audit_paired(train, test, val=val, n_bootstrap=100)
    assert paired.remedy.apply(test.embeddings).shape == np.asarray(test.embeddings).shape


def test_control_head_that_degrades_is_flagged():
    # the provenance direction carries task signal for every head, so the control head falls too
    data = make_observational(n=4_000, dim=12, seed=33, entangled=True, odds_ratio=20.0, provenance_strength=3.0)
    train, test = data.train_test()
    report = pt.audit_observational(train, test, n_bootstrap=200)
    flagged = [f for f in report.findings if f.code == "control_head_degrades"]
    assert flagged and report.details["control_drop"] >= 0.05
    clean = pt.audit_observational(*make_observational(n=3_000, dim=12, seed=31).train_test(), n_bootstrap=200)
    assert not [f for f in clean.findings if f.code == "control_head_degrades"]


def test_scores_instead_of_embeddings_are_rejected():
    train, test = make_observational(n=1_500, dim=12, seed=3).train_test()
    logits = lambda s: pt.Split(s.embeddings[:, :1], s.y, s.u, s.clusters)  # noqa: E731
    with pytest.raises(ValueError, match="penultimate layer"):
        pt.audit_observational(logits(train), logits(test))


def test_bootstrap_draws_give_the_intervals_and_pair_across_audits():
    data = make_observational(n=1_500, dim=12, seed=5)
    run = lambda h, seed=7: pt.audit_observational_crossfit(  # noqa: E731
        h, data.y, data.u, folds=data.folds, clusters=data.clusters, n_bootstrap=200, n_random=5, seed=seed
    )
    full, part, unpaired = run(data.embeddings), run(data.embeddings[:, :10]), run(data.embeddings[:, :10], seed=8)
    draws = full.details["bootstrap_draws"]
    assert draws["G"].shape == (200,)
    assert np.allclose(np.percentile(draws["G"], [2.5, 97.5]), full.G_ci)
    # same records and seed: each draw resamples the same patients in both audits, so the draws co-vary
    paired = np.corrcoef(draws["G"], part.details["bootstrap_draws"]["G"])[0, 1]
    other = np.corrcoef(draws["G"], unpaired.details["bootstrap_draws"]["G"])[0, 1]
    assert paired > 0.4 and abs(other) < 0.2


def test_missing_values_are_imputed_from_training_folds_only():
    data = make_observational(n=1_500, dim=12, seed=5)
    options = dict(folds=data.folds, clusters=data.clusters, n_bootstrap=100, n_random=5)
    complete = pt.audit_observational_crossfit(data.embeddings, data.y, data.u, **options)
    same = pt.audit_observational_crossfit(data.embeddings, data.y, data.u, impute_missing=True, **options)
    assert same.G == complete.G and same.G_after == complete.G_after

    holes = data.embeddings.copy()
    holes[np.random.default_rng(0).random(holes.shape) < 0.1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        pt.audit_observational_crossfit(holes, data.y, data.u, **options)
    imputed = pt.audit_observational_crossfit(holes, data.y, data.u, impute_missing=True, **options)
    assert np.isfinite(imputed.G) and imputed.verdict == complete.verdict

    # fill by hand with each fold's training medians and get the same audit, fold by fold
    for fold in np.unique(data.folds):
        test = data.folds == fold
        filled = holes.copy()
        medians = np.nanmedian(holes[~test], axis=0)
        filled[np.isnan(filled)] = np.take(medians, np.nonzero(np.isnan(filled))[1])
        by_hand = pt.audit_observational_crossfit(filled, data.y, data.u, test_folds=[fold], **options)
        inside = pt.audit_observational_crossfit(holes, data.y, data.u, test_folds=[fold], impute_missing=True, **options)
        assert by_hand.G == inside.G


def test_paired_audit_exposes_its_bootstrap_counts():
    train, val, test = make_paired(n_records=300, seed=4)
    report = pt.audit_paired(train, test, val=val, n_bootstrap=50, n_random=3, compute_lpi=False)
    counts = report.details["bootstrap_counts"]
    assert counts.shape == (51, len(test.y)) and np.all(counts[0] == 1)
    assert report.details["bootstrap_draws"]["G"].shape == (50,)


def test_paired_stress_association_and_control_seed_are_separate():
    train, val, test = make_paired(n_records=300, seed=4)
    options = dict(val=val, n_bootstrap=50, n_random=5, compute_lpi=False, seed=3)
    base = pt.audit_paired(train, test, **options)
    same = pt.audit_paired(train, test, stress_p_shortcut=0.6, control_seed=3, **options)
    assert same.G == base.G and np.array_equal(same.G_random, base.G_random)
    milder = pt.audit_paired(train, test, stress_p_shortcut=0.45, **options)
    assert milder.details["C"] == base.details["C"] and milder.G < base.G  # same heads, weaker stress
    other = pt.audit_paired(train, test, control_seed=99, **options)
    assert other.G == base.G and np.array_equal(other.G_ci, base.G_ci) and not np.array_equal(other.G_random, base.G_random)


def test_paired_cluster_bootstrap_resamples_whole_clusters():
    train, val, test = make_paired(n_records=300, seed=4)
    groups = pt.PairedSplit(test.embeddings, test.y, test.views, test.records,
                            clusters=np.asarray(test.records) // 10)  # ten records per cluster
    options = dict(val=val, n_bootstrap=200, n_random=5, compute_lpi=False, seed=3)
    unit, clustered = pt.audit_paired(train, test, **options), pt.audit_paired(train, groups, **options)
    assert unit.G == clustered.G and unit.G_after == clustered.G_after
    assert not np.array_equal(unit.G_ci, clustered.G_ci)
    counts = clustered.details["bootstrap_counts"]
    clusters = np.asarray(groups.clusters)
    for c in np.unique(clusters)[:5]:  # members of one cluster are always drawn together
        assert (counts[:, clusters == c] == counts[:, clusters == c][:, :1]).all()


def test_custom_localization_replaces_only_the_removal():
    data = make_observational(n=1_500, dim=12, seed=5)
    options = dict(folds=data.folds, clusters=data.clusters, n_bootstrap=100, n_random=5)
    default = pt.audit_observational_crossfit(data.embeddings, data.y, data.u, **options)
    ours = lambda z, y, u, rank, C: pt.intervene.conditional_direction(z, y, u, rank=rank, C=C)[0]  # noqa: E731
    same = pt.audit_observational_crossfit(data.embeddings, data.y, data.u, localize=ours, **options)
    assert same.G_after == default.G_after and np.array_equal(same.G_random, default.G_random)

    def marginal(z, y, u, rank, C):  # whitened cross-covariance with u: removes all linear u information
        whitening = pt.intervene.Whitening.fit(z)
        direction = (whitening.transform(z) - whitening.transform(z).mean(0)).T @ (u - u.mean())
        return pt.intervene.Subspace(whitening, (direction / np.linalg.norm(direction))[:, None])

    other = pt.audit_observational_crossfit(data.embeddings, data.y, data.u, localize=marginal, **options)
    assert other.G == default.G and other.G_after != default.G_after
    assert other.recover == default.recover  # Recover stays the conditional localization's
    with pytest.raises(ValueError, match="Subspace of rank 1"):
        pt.audit_observational_crossfit(data.embeddings, data.y, data.u, localize=lambda *a, **k: None, **options)


def test_remedy_is_given_only_when_certified():
    data = make_observational(n=2_000, dim=16, seed=11, entangled=True, odds_ratio=20.0, provenance_strength=3.0)
    report = pt.audit_observational(*data.train_test(), n_bootstrap=200, n_random=10)
    assert report.verdict == pt.Verdict.REMEDY_NOT_CERTIFIED
    assert report.remedy is None and report.removal is not None  # the evaluated removal stays available for analysis
    assert "do not deploy" in report.summary()
    certified = observational()
    assert certified.remedy is certified.removal is None  # cross-fitted: one removal per fold
    assert "pt.observational_remedy" in certified.summary()


def test_paired_test_records_must_not_occur_in_train():
    train, val, test = make_paired(n_records=300, seed=4)
    leaky = pt.PairedSplit(train.embeddings, train.y, train.views, train.records)
    with pytest.raises(ValueError, match="both train and test"):
        pt.audit_paired(train, leaky, val=val)


def test_input_mistakes_name_the_split_and_the_fix():
    train, test = make_observational(n=1_000, dim=8, seed=3).train_test()
    short = pt.Split(test.embeddings, test.y[:-1], test.u, test.clusters)
    with pytest.raises(ValueError, match="test.y"):
        pt.audit_observational(train, short)
    with pytest.raises(ValueError, match="columns"):
        pt.audit_observational(train, pt.Split(test.embeddings[:, :-1], test.y, test.u, test.clusters))
    with pytest.raises(ValueError, match="never occurs in train"):
        pt.audit_observational(train, pt.Split(test.embeddings, np.where(test.y == 1, 2, 0), test.u, test.clusters))
    with pytest.raises(ValueError, match="both train and test, or for neither"):
        pt.audit_observational(train, pt.Split(test.embeddings, test.y, test.u))
    with pytest.raises(TypeError, match="epsilonn"):
        pt.audit_observational(train, test, epsilonn=0.01)
    with pytest.raises(TypeError, match="must be a Split"):
        pt.audit_observational(train, (test.embeddings, test.y, test.u))
    paired_train, _, paired_test = make_paired(n_records=200, seed=4)
    with pytest.raises(TypeError, match="must be a PairedSplit"):
        pt.audit_paired(train, paired_test, C=1.0)


def test_removal_building_blocks_accept_any_labels():
    data = make_observational(n=1_500, dim=12, seed=5)
    codes = pt.observational_remedy(data.embeddings, data.y, data.u)
    labels = pt.observational_remedy(data.embeddings, np.where(data.y == 1, "abnormal", "normal"),
                                     np.where(data.u == 1, "device B", "device A"))
    assert np.allclose(codes.apply(data.embeddings), labels.apply(data.embeddings))
    with pytest.raises(ValueError, match="encode labels first"):
        pt.cell_weights(np.array(["a", "b"]), np.array([0, 1]), np.full((2, 2), 0.25))
