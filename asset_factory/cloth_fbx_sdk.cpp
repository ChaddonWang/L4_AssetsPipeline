#include <fbxsdk.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct Corner {
    int point;
    FbxVector4 normal;
    FbxVector2 uv;
};
struct Polygon {
    int material;
    std::vector<Corner> corners;
};
struct MeshData {
    std::string group, name;
    bool has_uv;
    std::vector<FbxVector4> points;
    std::vector<Polygon> polygons;
    std::vector<std::string> materials;
};

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

MeshData read_mesh(std::istream& input) {
    MeshData data;
    int points, polygons, materials;
    input >> data.group >> data.name >> points >> polygons >> data.has_uv >> materials;
    require(input.good() && points > 0 && polygons > 0 && materials >= 0, "Invalid mesh header");
    data.materials.resize(materials);
    for (auto& material : data.materials) input >> std::quoted(material);
    data.points.resize(points);
    for (auto& point : data.points) input >> point[0] >> point[1] >> point[2];
    data.polygons.resize(polygons);
    for (auto& polygon : data.polygons) {
        int count;
        input >> count >> polygon.material;
        require(input.good() && count >= 3, "Invalid polygon");
        polygon.corners.resize(count);
        for (auto& c : polygon.corners) {
            input >> c.point >> c.normal[0] >> c.normal[1] >> c.normal[2];
            if (data.has_uv) input >> c.uv[0] >> c.uv[1];
        }
    }
    require(input.good(), "Incomplete mesh arrays");
    return data;
}

void author(FbxScene* scene, FbxNode* parent, const MeshData& data) {
    auto* node = FbxNode::Create(scene, data.name.c_str());
    auto* mesh = FbxMesh::Create(scene, data.name.c_str());
    parent->AddChild(node);
    node->SetNodeAttribute(mesh);
    mesh->InitControlPoints(static_cast<int>(data.points.size()));
    for (size_t i = 0; i < data.points.size(); ++i) mesh->SetControlPointAt(data.points[i], static_cast<int>(i));
    auto* normals = mesh->CreateElementNormal();
    normals->SetMappingMode(FbxGeometryElement::eByPolygonVertex);
    normals->SetReferenceMode(FbxGeometryElement::eDirect);
    FbxGeometryElementUV* uv = nullptr;
    if (data.has_uv) {
        uv = mesh->CreateElementUV("MaterialUV");
        uv->SetMappingMode(FbxGeometryElement::eByPolygonVertex);
        uv->SetReferenceMode(FbxGeometryElement::eDirect);
    }
    for (const auto& material : data.materials) node->AddMaterial(FbxSurfacePhong::Create(scene, material.c_str()));
    FbxGeometryElementMaterial* assignment = nullptr;
    if (!data.materials.empty()) {
        assignment = mesh->CreateElementMaterial();
        assignment->SetMappingMode(FbxGeometryElement::eByPolygon);
        assignment->SetReferenceMode(FbxGeometryElement::eIndexToDirect);
    }
    for (const auto& face : data.polygons) {
        mesh->BeginPolygon(face.material, -1, -1, false);
        for (const auto& corner : face.corners) {
            mesh->AddPolygon(corner.point);
            normals->GetDirectArray().Add(corner.normal);
            if (uv) uv->GetDirectArray().Add(corner.uv);
        }
        mesh->EndPolygon();
    }
}

FbxNode* child(FbxNode* parent, const std::string& name) {
    for (int i = 0; i < parent->GetChildCount(); ++i) {
        auto* node = parent->GetChild(i);
        if (name == node->GetName()) return node;
    }
    throw std::runtime_error("Missing FBX node " + name);
}

bool close(double a, double b) { return std::abs(a - b) <= 1e-9; }

void verify(FbxNode* node, const MeshData& expected) {
    auto* mesh = node->GetMesh();
    require(mesh != nullptr, "Expected a mesh");
    require(mesh->GetControlPointsCount() == static_cast<int>(expected.points.size()), "Control-point count changed");
    require(mesh->GetPolygonCount() == static_cast<int>(expected.polygons.size()), "Polygon count changed");
    require(node->GetMaterialCount() == static_cast<int>(expected.materials.size()), "Material count changed");
    for (size_t i = 0; i < expected.materials.size(); ++i)
        require(expected.materials[i] == node->GetMaterial(static_cast<int>(i))->GetName(), "Material name changed");
    auto* assignment = mesh->GetElementMaterial();
    require(expected.materials.empty() || assignment != nullptr, "Material mapping missing");
    FbxStringList sets;
    mesh->GetUVSetNames(sets);
    require(sets.GetCount() == static_cast<int>(expected.has_uv), "UV set count changed");
    for (size_t i = 0; i < expected.points.size(); ++i) {
        const auto actual = mesh->GetControlPointAt(static_cast<int>(i));
        for (int k = 0; k < 3; ++k) require(close(actual[k], expected.points[i][k]), "Control-point order or position changed");
    }
    for (int i = 0; i < mesh->GetPolygonCount(); ++i) {
        const auto& polygon = expected.polygons[i];
        require(mesh->GetPolygonSize(i) == static_cast<int>(polygon.corners.size()), "Polygon degree changed");
        if (assignment) {
            int index = assignment->GetMappingMode() == FbxGeometryElement::eAllSame ? 0 : i;
            require(assignment->GetIndexArray().GetAt(index) == polygon.material, "Material assignment changed");
        }
        for (int j = 0; j < mesh->GetPolygonSize(i); ++j) {
            const auto& corner = polygon.corners[j];
            require(mesh->GetPolygonVertex(i, j) == corner.point, "Face index or winding changed");
            FbxVector4 normal;
            require(mesh->GetPolygonVertexNormal(i, j, normal), "Missing normal");
            for (int k = 0; k < 3; ++k) require(close(normal[k], corner.normal[k]), "Corner normal changed");
            if (expected.has_uv) {
                FbxVector2 value;
                bool unmapped = false;
                require(mesh->GetPolygonVertexUV(i, j, "MaterialUV", value, unmapped) && !unmapped
                        && close(value[0], corner.uv[0]) && close(value[1], corner.uv[1]), "Corner UV changed");
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    auto* manager = FbxManager::Create();
    try {
        manager->SetIOSettings(FbxIOSettings::Create(manager, IOSROOT));
        std::ifstream input(argv[1]);
        int count;
        input >> count;
        require(input.good() && (count == 3 || count == 5), "Expected three role meshes and optionally a bind pair");
        auto* scene = FbxScene::Create(manager, "Cloth");
        scene->GetGlobalSettings().SetSystemUnit(FbxSystemUnit::cm);
        scene->GetGlobalSettings().SetAxisSystem(FbxAxisSystem::MayaYUp);
        std::map<std::string, FbxNode*> groups;
        std::vector<MeshData> meshes;
        for (int i = 0; i < count; ++i) {
            auto data = read_mesh(input);
            if (!groups.count(data.group)) {
                auto* group = FbxNode::Create(scene, data.group.c_str());
                group->SetNodeAttribute(FbxNull::Create(scene, ""));
                scene->GetRootNode()->AddChild(group);
                groups[data.group] = group;
            }
            author(scene, groups.at(data.group), data);
            meshes.push_back(std::move(data));
        }
        auto* writer = FbxExporter::Create(manager, "");
        require(writer->Initialize(argv[2], -1, manager->GetIOSettings()), writer->GetStatus().GetErrorString());
        require(writer->Export(scene), writer->GetStatus().GetErrorString());
        writer->Destroy();
        auto* reader = FbxImporter::Create(manager, "");
        auto* reloaded = FbxScene::Create(manager, "Roundtrip");
        require(reader->Initialize(argv[2], -1, manager->GetIOSettings()), reader->GetStatus().GetErrorString());
        require(reader->Import(reloaded), reader->GetStatus().GetErrorString());
        require(reloaded->GetGlobalSettings().GetAxisSystem() == FbxAxisSystem::MayaYUp
                && reloaded->GetGlobalSettings().GetSystemUnit() == FbxSystemUnit::cm, "Units or axis changed");
        auto* root = reloaded->GetRootNode();
        require(root->GetChildCount() == static_cast<int>(groups.size()), "Root group count changed");
        for (const auto& data : meshes) {
            auto* group = child(root, data.group);
            require(group->GetMesh() == nullptr, "Expected a group node");
            verify(child(group, data.name), data);
            std::cout << data.group << '/' << data.name << " verified\n";
        }
        manager->Destroy();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        manager->Destroy();
        return 1;
    }
}
