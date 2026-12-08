#include <fbxsdk.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

void text(std::ostream& out, std::string value) {
    for (char& c : value) {
        if (static_cast<unsigned char>(c) < 32) c = '_';
    }
    out << std::quoted(value) << ' ';
}

void vector(std::ostream& out, const FbxVector4& value) {
    out << value[0] << ' ' << value[1] << ' ' << value[2] << ' ';
}

void material(std::ostream& out, FbxSurfaceMaterial* mat) {
    text(out, mat->GetName());
    auto diffuse = mat->FindProperty(FbxSurfaceMaterial::sDiffuse);
    auto color = diffuse.IsValid() ? diffuse.Get<FbxDouble3>() : FbxDouble3(.6, .6, .6);
    out << color[0] << ' ' << color[1] << ' ' << color[2] << ' ';
    for (const char* slot : {FbxSurfaceMaterial::sDiffuse, FbxSurfaceMaterial::sNormalMap,
                             FbxSurfaceMaterial::sBump, FbxSurfaceMaterial::sEmissive,
                             FbxSurfaceMaterial::sTransparentColor}) {
        auto property = mat->FindProperty(slot);
        require(property.GetSrcObjectCount<FbxTexture>() <= 1 &&
                property.GetSrcObjectCount<FbxLayeredTexture>() == 0, "Multiple or layered FBX textures");
        auto* texture = property.GetSrcObject<FbxFileTexture>();
        require(texture || property.GetSrcObjectCount<FbxTexture>() == 0, "Unsupported FBX texture");
        text(out, texture ? texture->GetRelativeFileName() : "");
        text(out, texture ? texture->GetFileName() : "");
    }
    out << '\n';
}

void visit(FbxNode* node, const std::string& parent, const std::string& group, std::ostream& out) {
    const std::string name = node->GetName();
    const std::string path = parent + "/" + name;
    const std::string owner = name.rfind("group_", 0) == 0 ? name : group;
    if (auto* mesh = node->GetMesh()) {
        require(mesh->GetDeformerCount() == 0, "FBX mesh contains deformers");
        int points = mesh->GetControlPointsCount();
        int faces = mesh->GetPolygonCount();
        require(points > 0 && faces > 0, "FBX mesh is empty");
        FbxStringList sets;
        mesh->GetUVSetNames(sets);
        text(out, path);
        text(out, owner);
        text(out, name);
        out << points << ' ' << faces << ' ' << sets.GetCount() << ' ' << node->GetMaterialCount() << '\n';
        FbxAMatrix geometry(node->GetGeometricTranslation(FbxNode::eSourcePivot),
                            node->GetGeometricRotation(FbxNode::eSourcePivot),
                            node->GetGeometricScaling(FbxNode::eSourcePivot));
        const auto transform = node->EvaluateGlobalTransform() * geometry;
        auto origin = transform.MultT(FbxVector4(0, 0, 0));
        vector(out, origin);
        for (const auto& axis : {FbxVector4(1, 0, 0), FbxVector4(0, 1, 0), FbxVector4(0, 0, 1)})
            vector(out, transform.MultT(axis) - origin);
        out << '\n';
        for (int i = 0; i < node->GetMaterialCount(); ++i) material(out, node->GetMaterial(i));
        for (int i = 0; i < points; ++i) {
            vector(out, mesh->GetControlPointAt(i));
            out << '\n';
        }
        auto* mapping = mesh->GetElementMaterial();
        for (int face = 0; face < faces; ++face) {
            const int count = mesh->GetPolygonSize(face);
            int slot = node->GetMaterialCount() == 1 ? 0 : -1;
            if (mapping && mapping->GetIndexArray().GetCount() > 0) {
                const auto mode = mapping->GetMappingMode();
                require(mode == FbxGeometryElement::eByPolygon || mode == FbxGeometryElement::eAllSame,
                        "Unsupported FBX material mapping");
                const int index = mode == FbxGeometryElement::eByPolygon ? face : 0;
                require(index < mapping->GetIndexArray().GetCount(), "Incomplete FBX material mapping");
                slot = mapping->GetIndexArray().GetAt(index);
            }
            out << count << ' ' << slot << '\n';
            for (int corner = 0; corner < count; ++corner) {
                FbxVector4 normal;
                FbxVector2 uv;
                bool unmapped = false;
                const bool has_normal = mesh->GetPolygonVertexNormal(face, corner, normal);
                const bool has_uv = sets.GetCount() && mesh->GetPolygonVertexUV(face, corner, sets.GetStringAt(0), uv, unmapped)
                                    && !unmapped;
                out << mesh->GetPolygonVertex(face, corner) << ' ' << has_normal << ' ';
                vector(out, has_normal ? normal : FbxVector4(0, 0, 0));
                out << has_uv << ' ' << (has_uv ? uv[0] : 0.) << ' ' << (has_uv ? uv[1] : 0.) << '\n';
            }
        }
    }
    for (int i = 0; i < node->GetChildCount(); ++i) visit(node->GetChild(i), path, owner, out);
}
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    FbxManager* manager = FbxManager::Create();
    try {
        require(manager, "Cannot initialize FBX SDK");
        auto* settings = FbxIOSettings::Create(manager, IOSROOT);
        manager->SetIOSettings(settings);
        settings->SetBoolProp(IMP_FBX_EXTRACT_EMBEDDED_DATA, false);
        auto* scene = FbxScene::Create(manager, "surface_source");
        auto* importer = FbxImporter::Create(manager, "");
        if (!importer->Initialize(argv[1], -1, settings) || !importer->Import(scene))
            throw std::runtime_error(importer->GetStatus().GetErrorString());
        const double scale = scene->GetGlobalSettings().GetSystemUnit().GetScaleFactor() / 100.;
        int sign = 0;
        const auto axis = scene->GetGlobalSettings().GetAxisSystem().GetUpVector(sign);
        FbxAxisSystem::MayaZUp.ConvertScene(scene);
        std::ofstream out(argv[2]);
        require(out.good(), "Cannot open FBX inspection output");
        out << std::setprecision(17) << scale << ' ' << axis << ' ' << sign << '\n';
        auto* root = scene->GetRootNode();
        for (int i = 0; i < root->GetChildCount(); ++i) visit(root->GetChild(i), "", "", out);
        out.close();
        require(out.good(), "Cannot write FBX inspection output");
        manager->Destroy();
        return 0;
    } catch (const std::exception& error) {
        if (manager) manager->Destroy();
        std::cerr << error.what() << '\n';
        return 1;
    }
}
