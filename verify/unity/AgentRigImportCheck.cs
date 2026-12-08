// AgentRig Unity import check.
//
// STATUS: NOT RUN. Unity 6 batchmode on this machine exits 198 with
// "No valid Unity Editor license found" and the entitlement server returns
// 404, so this could not be executed. It is written to the standard
// batchmode pattern but is unverified — expect to iterate on first run.
//
// Reads AgentRig/request.json and writes AgentRig/result.json:
//   { "glb": "Assets/AgentRig/biped.glb", "clip_names": ["idle", ...] }
//
// It imports the rig, instantiates the prefab, samples each clip across its
// timeline and asserts that bone transforms actually change. A rig whose
// animation failed to import poses identically at every sample, which is the
// exact defect this exists to catch.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

public static class AgentRigImportCheck
{
    private const string RequestPath = "AgentRig/request.json";
    private const string ResultPath = "AgentRig/result.json";

    [Serializable]
    private class Request
    {
        public string glb;
        public List<string> clip_names = new List<string>();
    }

    [Serializable]
    private class ClampedClip
    {
        public string name;
        public bool ok;
        public double start_time;
        public double length;
        public int samples;
        public int changed;
        public List<string> errors = new List<string>();
    }

    [Serializable]
    private class Result
    {
        public bool ok;
        public int import_errors;
        public List<string> errors = new List<string>();
        public List<ClampedClip> clips = new List<ClampedClip>();
    }

    // Two passes are needed the first time: Unity must compile the editor
    // assembly before -executeMethod can find this method. Run Unity once, then
    // again; InitializeOnLoad makes the check run on the second launch.
    [InitializeOnLoad]
    private static class AutoRun
    {
        static AutoRun()
        {
            EditorApplication.delayCall += () =>
            {
                if (File.Exists(RequestPath)) Run();
            };
        }
    }

    public static void Run()
    {
        var result = new Result();
        Request req = null;
        try
        {
            req = JsonUtility.FromJson<Request>(File.ReadAllText(RequestPath));
        }
        catch (Exception e)
        {
            result.ok = false;
            result.errors.Add("cannot read request.json: " + e.Message);
            Finish(result);
            return;
        }

        if (string.IsNullOrEmpty(req?.glb) || !File.Exists(req.glb))
        {
            result.ok = false;
            result.errors.Add("glb not found: " + (req?.glb ?? "<null>"));
            Finish(result);
            return;
        }

        AssetDatabase.ImportAsset(req.glb, ImportAssetOptions.ForceSynchronousImport);

        var go = AssetDatabase.LoadAssetAtPath<GameObject>(req.glb);
        if (go == null)
        {
            result.ok = false;
            result.errors.Add("LoadAssetAtPath returned null for " + req.glb);
            Finish(result);
            return;
        }

        var instance = UnityEngine.Object.Instantiate(go);
        var anim = instance.GetComponentInChildren<Animation>();
        var clipNames = req.clip_names != null && req.clip_names.Count > 0
            ? req.clip_names
            : new List<string>();

        // Resolution: sampled from the clip itself rather than a library guess.
        foreach (var name in clipNames)
        {
            var rec = new ClampedClip { name = name, ok = false };
            var state = anim != null ? anim[name] : null;
            if (state == null)
            {
                rec.errors.Add("clip not found on the Animation component: " + name);
                result.clips.Add(rec);
                continue;
            }

            rec.start_time = state.clip.startTimeSec();
            rec.stop_time = state.clip.stopTimeSec();
            rec.samples = 10;
            double span = rec.stop_time - rec.start_time;
            var first = SampleBones(instance);
            var changed = 0;
            var total = 0;

            if (anim != null && first.Count > 0)
            {
                for (int i = 1; i <= rec.samples; i++)
                {
                    double t = rec.start_time + span * (i / (double)rec.samples);
                    state.time = (float)t;
                    anim.Sample();
                    var now = SampleBones(instance);
                    for (int b = 0; b < Mathf.Min(first.Count, now.Count); b++)
                    {
                        total++;
                        if (!NearlyEqual(first[b], now[b])) changed++;
                    }
                }
            }
            rec.changed = changed;
            rec.ok = changed > 0;
            if (!rec.ok)
                rec.errors.Add("no bone moved across " + rec.samples + " samples");
            result.clips.Add(rec);
        }

        result.ok = result.clips.Count > 0 && result.clips.All(c => c.ok);
        if (result.clips.Count == 0)
            result.errors.Add("no clips were tested (none requested or none found)");
        Finish(result);
    }

    private static List<Vector3> SampleBones(GameObject instance)
    {
        var outv = new List<Vector3>();
        var anims = instance.GetComponentsInChildren<Animator>(true);
        var smrs = instance.GetComponentsInChildren<SkinnedMeshRenderer>(true);
        foreach (var s in smrs)
            if (s.bones != null)
                foreach (var b in s.bones)
                    outv.Add(b != null ? b.position : Vector3.zero);
        if (outv.Count == 0 && anims.Length > 0)
            outv.Add(anims[0].transform.position);
        return outv;
    }

    private static bool NearlyEqual(Vector3 a, Vector3 b)
    {
        return (a - b).sqrMagnitude < 1e-12f;
    }

    private static void Finish(Result result)
    {
        File.WriteAllText(ResultPath, JsonUtility.ToJson(result, true));
        Debug.Log("[AgentRig] " + (result.ok ? "PASS" : "FAIL")
                  + " - result written to " + ResultPath);
        if (Application.isBatchMode) EditorApplication.Exit(result.ok ? 0 : 1);
    }
}