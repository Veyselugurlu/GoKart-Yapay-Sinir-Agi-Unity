using System.Collections.Generic;
using System.Globalization;
using UnityEngine;

/// <summary>
/// Centre line of the track (Resources/centerline.csv, made by tools/make_centerline.py from the terrain heights).
/// Used only for measuring: how far along the lap a kart is, and whether it has left the road.
/// The karts themselves never see it.
/// </summary>
public class TrackPath
{
    public readonly List<Vector3> points = new List<Vector3>();
    public readonly List<float> cumulative = new List<float>();  // arc length at each point
    public float Length { get; private set; }

    static TrackPath instance;
    public static TrackPath Instance => instance ??= Load();

    static TrackPath Load()
    {
        var path = new TrackPath();
        var text = Resources.Load<TextAsset>("centerline");
        foreach (string line in text.text.Split('\n'))
        {
            string[] c = line.Trim().Split(',');
            if (c.Length != 2 || !float.TryParse(c[0], NumberStyles.Float, CultureInfo.InvariantCulture, out float x)) continue;
            path.points.Add(new Vector3(x, 0, float.Parse(c[1], CultureInfo.InvariantCulture)));
        }
        float s = 0;
        for (int i = 0; i < path.points.Count; i++)
        {
            path.cumulative.Add(s);
            s += Vector3.Distance(path.points[i], path.points[(i + 1) % path.points.Count]);
        }
        path.Length = s;
        return path;
    }

    /// <summary>Nearest centre line point; searches around the previous index when one is given.</summary>
    public int Nearest(Vector3 pos, int hint = -1, int window = 40)
    {
        pos.y = 0;
        int n = points.Count, best = 0;
        float bestD = float.MaxValue;
        int from = hint < 0 ? 0 : hint - window, to = hint < 0 ? n : hint + window;
        for (int k = from; k < to; k++)
        {
            int i = ((k % n) + n) % n;
            float d = (points[i] - pos).sqrMagnitude;
            if (d < bestD) { bestD = d; best = i; }
        }
        return best;
    }

    /// <summary>Point on the centre line at arc length s (wraps around the lap).</summary>
    public Vector3 PointAt(float s, out Vector3 tangent)
    {
        s = Mathf.Repeat(s, Length);
        int i = cumulative.BinarySearch(s);
        if (i < 0) i = ~i - 1;
        int j = (i + 1) % points.Count;
        float seg = Vector3.Distance(points[i], points[j]);
        float t = seg > 0 ? (s - cumulative[i]) / seg : 0;
        tangent = (points[j] - points[i]).normalized;
        return Vector3.Lerp(points[i], points[j], t);
    }

    /// <summary>The road is the low part of the terrain; the walls are about 15 units high.</summary>
    public static bool OnRoad(Vector3 pos, Terrain terrain) => terrain.SampleHeight(pos) < 0.5f;
}

/// <summary>Follows one kart along the centre line and adds up the distance it has covered.</summary>
public class LapTracker
{
    readonly TrackPath path = TrackPath.Instance;
    int index = -1;
    public float Distance { get; private set; }   // signed: driving backwards reduces it
    public float Laps => Distance / path.Length;
    public int Index => index;

    public void Update(Vector3 pos)
    {
        int next = path.Nearest(pos, index);
        if (index >= 0)
        {
            float d = path.cumulative[next] - path.cumulative[index];
            if (d > path.Length / 2) d -= path.Length;        // crossed the start of the line backwards
            else if (d < -path.Length / 2) d += path.Length;  // crossed it forwards
            Distance += d;
        }
        index = next;
    }
}
