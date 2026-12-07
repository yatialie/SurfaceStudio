using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;

public static class SurfaceImportCheck
{
    [Serializable] private class Result
    {
        public string version;
        public int triangles;
        public float uvArea;
        public int seamPoints;
        public int directObjTriangles;
        public float[] chartExtentsMetres;
        public float[] objExtentsMetres;
    }

    public static void Run()
    {
        try
        {
            var result = new Result { version = Application.unityVersion };
            var sides = new[] { new HashSet<Vector3Int>(), new HashSet<Vector3Int>() };
            var chartModel = ReadModel("Assets/chart.fbx");
            result.chartExtentsMetres = Extents(chartModel);
            foreach (var filter in chartModel)
            {
                var mesh = filter.sharedMesh;
                var uv = mesh.uv;
                var verts = mesh.vertices;
                var indices = mesh.triangles;
                if (uv.Length != verts.Length) throw new Exception("Missing UV0");
                result.triangles += indices.Length / 3;
                for (int i = 0; i < indices.Length; i += 3)
                {
                    var a = uv[indices[i]];
                    var b = uv[indices[i + 1]] - a;
                    var c = uv[indices[i + 2]] - a;
                    result.uvArea += Mathf.Abs(b.x * c.y - b.y * c.x) * 0.5f;
                }
                for (int i = 0; i < verts.Length; i++)
                {
                    int side = Mathf.RoundToInt(uv[i].y);
                    if ((side == 0 || side == 1) && Mathf.Abs(uv[i].y - side) < 0.000001f)
                    {
                        var p = filter.transform.TransformPoint(verts[i]);
                        sides[side].Add(Vector3Int.RoundToInt(p * 100000f));
                    }
                }
            }
            result.seamPoints = sides[0].Count;
            if (Mathf.Abs(result.uvArea - 1) > 0.0001f || result.seamPoints < 2 ||
                !sides[0].SetEquals(sides[1])) throw new Exception("Paired chart seam or UV area mismatch");
            var full = ReadModel("Assets/full.obj");
            result.objExtentsMetres = Extents(full);
            foreach (var f in full) result.directObjTriangles += f.sharedMesh.triangles.Length / 3;
            File.WriteAllText(Path.Combine(Application.dataPath, "../unity-result.json"),
                              JsonUtility.ToJson(result, true));
            EditorApplication.Exit(0);
        }
        catch (Exception ex) { Debug.LogException(ex); EditorApplication.Exit(1); }
    }

    private static float[] Extents(MeshFilter[] filters)
    {
        Vector3 min = Vector3.positiveInfinity, max = Vector3.negativeInfinity;
        foreach (var filter in filters)
            foreach (var v in filter.sharedMesh.vertices)
            {
                var p = filter.transform.TransformPoint(v);
                min = Vector3.Min(min, p);
                max = Vector3.Max(max, p);
            }
        Vector3 extent = max-min;
        var values = new[] {extent.x, extent.y, extent.z};
        Array.Sort(values);
        return values;
    }

    private static MeshFilter[] ReadModel(string path)
    {
        var importer = AssetImporter.GetAtPath(path) as ModelImporter;
        if (importer == null) throw new Exception("Missing model importer: " + path);
        importer.isReadable = true;
        importer.SaveAndReimport();
        var root = AssetDatabase.LoadAssetAtPath<GameObject>(path);
        if (root == null) throw new Exception("Cannot load " + path);
        return root.GetComponentsInChildren<MeshFilter>(true);
    }
}
