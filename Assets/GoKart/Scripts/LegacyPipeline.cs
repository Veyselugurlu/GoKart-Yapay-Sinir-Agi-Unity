using System;
using System.Collections.Generic;
using System.Linq;

/// <summary>
/// Data handling of the earlier course version, kept only for the comparison experiment:
/// distances rounded with Round(x) = Round(x) / 2 (only 0 and 0.5 survive), commands rounded the same way,
/// rows kept only when both commands are non-zero (the && condition), duplicate rows removed,
/// targets mapped from [-1, 1] to [0, 1] for training and mapped back when driving.
/// </summary>
public static class LegacyPipeline
{
    public static double RoundOld(double x) => Math.Round(x, MidpointRounding.AwayFromZero) / 2.0;

    // v2 closeness c = 1 - d/D  ->  old value 1 - Round(d/D), and 0 when the ray hit nothing
    public static List<double> Inputs(List<double> closeness) =>
        closeness.Select(c => c > 0 ? 1.0 - RoundOld(1.0 - c) : 0.0).ToList();

    public static double MapTo01(double v) => (Math.Max(-1, Math.Min(1, v)) + 1) / 2;
    public static double MapFrom01(double v) => Math.Max(0, Math.Min(1, v)) * 2 - 1;

    /// <summary>Turns v2 rows into the training rows the earlier version would have produced.</summary>
    public static List<(List<double> x, List<double> y)> Convert(IEnumerable<(List<double> x, List<double> y)> rows)
    {
        var seen = new HashSet<string>();
        var result = new List<(List<double> x, List<double> y)>();
        foreach (var (x, y) in rows)
        {
            var xi = Inputs(x);
            double t = RoundOld(y[0]), r = RoundOld(y[1]);
            if (t == 0 || r == 0) continue;                       // old condition: && instead of ||
            string key = string.Join(",", xi) + "," + t + "," + r;
            if (!seen.Add(key)) continue;                          // old: only rows not in the list yet
            result.Add((xi, new List<double> { MapTo01(t), MapTo01(r) }));
        }
        return result;
    }
}
