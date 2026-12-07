# MikkTSpace

The unmodified mikktspace.c and mikktspace.h are from [MikkTSpace](https://github.com/mmikk/MikkTSpace/tree/3e895b49d05ea07e4c2133156cfa94369e19e409). The zlib license notice is preserved in both source files. tangent_bridge.c exposes the triangle-array callback adapter used by Surface Studio.

Windows x64 build with Zig 0.13.0, from this directory:

    zig cc -target x86_64-windows-gnu -O2 -g0 -shared tangent_bridge.c mikktspace.c -o surface_mikk.dll

The bundled DLL is used for baking, inspection and writing authored tangents. It requires no compiler at runtime.

