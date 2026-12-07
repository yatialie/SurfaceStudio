using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using UnityEditor;
using UnityEngine;

public static class IntrinsicNodesCheck
{
    [Serializable] public class Pair { public string drawer; public string handle; }
    [Serializable] public class Job { public string asset; public int triangles; public Pair[] pairs; }
    [Serializable] public class Result {
        public string unity, source;
        public int meshes, triangles, checkedPairs;
        public float maxFollowError, maxSiblingMovement;
        public string[] textures;
    }
    public static void Run()
    {
        try
        {
            var job = JsonUtility.FromJson<Job>(File.ReadAllText("job.json"));
            AssetDatabase.ImportAsset(job.asset, ImportAssetOptions.ForceSynchronousImport);
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(job.asset);
            if (!prefab) throw new Exception("No imported GameObject prefab at " + job.asset);
            var model = UnityEngine.Object.Instantiate(prefab);
            var nodes = model.GetComponentsInChildren<Transform>(true);
            var filters = model.GetComponentsInChildren<MeshFilter>(true);
            var result = new Result { unity=Application.unityVersion, source=job.asset, meshes=filters.Length };
            foreach (var filter in filters) {
                var m=filter.sharedMesh;
                if (!m.HasVertexAttribute(UnityEngine.Rendering.VertexAttribute.TexCoord0)) throw new Exception("Missing UVs");
                for(int i=0;i<m.subMeshCount;i++) result.triangles+=(int)m.GetIndexCount(i)/3;
            }
            if (result.triangles!=job.triangles) throw new Exception("Triangle count " + result.triangles + " expected " + job.triangles);
            foreach (var pair in job.pairs) {
                var drawer = nodes.Single(t=>t.name==pair.drawer);
                var handle = nodes.Single(t=>t.name==pair.handle);
                if (handle.parent!=drawer) throw new Exception("Incorrect parent: " + pair.handle);
                var before = nodes.ToDictionary(t=>t,t=>t.position);
                var local=drawer.localPosition;
                drawer.position+=Vector3.forward*.05f;
                var follow=Vector3.Distance(handle.position-before[handle], Vector3.forward*.05f);
                result.maxFollowError=Mathf.Max(result.maxFollowError,follow);
                foreach(var t in nodes)
                    if(!t.IsChildOf(drawer)) result.maxSiblingMovement=Mathf.Max(result.maxSiblingMovement,Vector3.Distance(t.position,before[t]));
                drawer.localPosition=local;
                result.checkedPairs++;
            }
            if (result.maxFollowError>.00001f || result.maxSiblingMovement>.00001f) throw new Exception("Hierarchy movement mismatch");
            var textures=new HashSet<string>();
            foreach(var renderer in model.GetComponentsInChildren<Renderer>(true))
                foreach(var material in renderer.sharedMaterials.Where(m=>m))
                    foreach(var key in material.GetTexturePropertyNames()) {
                        var t=material.GetTexture(key);
                        if(t) textures.Add(key+" "+t.name+" "+t.width+"x"+t.height);
                    }
            result.textures=textures.OrderBy(x=>x).ToArray();
            if (job.asset.EndsWith(".glb") && result.textures.Length<3) {
                var importer=AssetImporter.GetAtPath(job.asset);
                var report=importer.GetType().GetField("reportItems",BindingFlags.NonPublic|BindingFlags.Public|BindingFlags.Instance);
                var entries=report?.GetValue(importer) as Array;
                if(entries!=null) foreach(var item in entries) Debug.LogError("glTFast detail: "+item);
                throw new Exception("Expected bound base color, metallic-roughness and normal textures");
            }
            File.WriteAllText("result.json",JsonUtility.ToJson(result,true));EditorApplication.Exit(0);
        }
        catch(Exception e) {Debug.LogException(e);EditorApplication.Exit(1);}
    }
}
