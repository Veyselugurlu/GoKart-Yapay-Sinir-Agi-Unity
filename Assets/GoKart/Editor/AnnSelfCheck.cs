using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

/// <summary>
/// Tools > Go-Kart > Run ANN self-check. Tests the network maths, not the driving:
///   1. the 5-10-2 network has 82 weights and biases,
///   2. the gradients used by back propagation match numerical derivatives of the error,
///   3. weights written with PrintWeights come back unchanged with LoadWeights,
///   4. broken weight strings (wrong length, text, NaN) are rejected.
/// </summary>
public static class AnnSelfCheck
{
    [MenuItem("Tools/Go-Kart/Run ANN self-check")]
    public static void RunFromMenu() => Run();

    public static bool Run()
    {
        bool savedLegacy = ANN.legacyUpdate;
        ANN.legacyUpdate = false;
        var results = new List<(string name, bool ok, string detail)>();
        try
        {
            UnityEngine.Random.InitState(7);
            var ann = new ANN(5, 2, 1, 10, 0.1);
            results.Add(("82 parameters", ann.ParameterCount == 82, $"found {ann.ParameterCount}"));

            // Gradient check: one training step with a small alpha changes each weight by -alpha * dE/dw.
            var x = new List<double> { 0.8, 0.1, 0.35, 0.0, 0.6 };
            var y = new List<double> { 1.0, -1.0 };
            string before = ann.PrintWeights();
            double[] w0 = Parse(before);
            const double alpha = 1e-4, eps = 1e-6;
            ann.alpha = alpha;
            ann.Train(x, y);
            double[] w1 = Parse(ann.PrintWeights());
            double worst = 0;
            for (int i = 0; i < w0.Length; i++)
            {
                double analytic = -(w1[i] - w0[i]) / alpha;
                double numeric = (Error(w0, i, +eps, x, y) - Error(w0, i, -eps, x, y)) / (2 * eps);
                double rel = Math.Abs(analytic - numeric) / Math.Max(1e-6, Math.Abs(analytic) + Math.Abs(numeric));
                worst = Math.Max(worst, rel);
            }
            results.Add(("gradient check (tanh derivative 1 - y^2)", worst < 1e-3, $"largest relative difference {worst:0.###E+0}"));

            // Save / load
            ann.LoadWeights(before);
            var copy = new ANN(5, 2, 1, 10, 0.1);
            copy.LoadWeights(ann.PrintWeights());
            var o1 = ann.CalcOutput(x); var o2 = copy.CalcOutput(x);
            results.Add(("save/load gives identical outputs", copy.PrintWeights() == before && o1.SequenceEqual(o2), ""));

            string tmp = Path.Combine(Path.GetTempPath(), "gokart_selfcheck_weights.txt");
            File.WriteAllLines(tmp, new[] { "header", before });
            var back = new ANN(5, 2, 1, 10, 0.1);
            back.LoadWeights(File.ReadAllLines(tmp)[1]);
            results.Add(("save/load through a file", back.PrintWeights() == before, ""));
            File.Delete(tmp);

            // Broken files
            string[] parts = before.Split(',');
            results.Add(("81 values rejected", Rejects(string.Join(",", parts.Take(81))), ""));
            results.Add(("83 values rejected", Rejects(before + ",0.5"), ""));
            results.Add(("text value rejected", Rejects(string.Join(",", parts.Take(81)) + ",abc"), ""));
            results.Add(("NaN rejected", Rejects(string.Join(",", parts.Take(81)) + ",NaN"), ""));
            results.Add(("empty string rejected", Rejects(""), ""));
        }
        catch (Exception e)
        {
            results.Add(("exception", false, e.Message));
        }
        finally
        {
            ANN.legacyUpdate = savedLegacy;
        }

        bool all = results.All(r => r.ok);
        foreach (var r in results)
            Debug.Log($"ANN self-check: {(r.ok ? "PASS" : "FAIL")}  {r.name}  {r.detail}");
        Debug.Log("ANN_SELF_CHECK " + (all ? "PASSED" : "FAILED") + $" ({results.Count(r => r.ok)}/{results.Count})");
        return all;
    }

    static double[] Parse(string s) => s.Split(',').Select(v => double.Parse(v, CultureInfo.InvariantCulture)).ToArray();

    // E = 1/2 * sum (target - output)^2 with weight i shifted by d
    static double Error(double[] w, int i, double d, List<double> x, List<double> y)
    {
        var shifted = (double[])w.Clone();
        shifted[i] += d;
        var ann = new ANN(5, 2, 1, 10, 0.1);
        ann.LoadWeights(string.Join(",", shifted.Select(v => v.ToString("R", CultureInfo.InvariantCulture))));
        var o = ann.CalcOutput(x);
        return 0.5 * ((y[0] - o[0]) * (y[0] - o[0]) + (y[1] - o[1]) * (y[1] - o[1]));
    }

    static bool Rejects(string weights)
    {
        try { new ANN(5, 2, 1, 10, 0.1).LoadWeights(weights); return false; }
        catch (InvalidDataException) { return true; }
    }
}
