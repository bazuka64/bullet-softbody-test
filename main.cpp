// ============================================================
//  Dakimakura Soft Body Simulation
//  Bullet Physics (btSoftBody) + OpenGL 3.3 + GLFW + GLEW
// ============================================================

#include <BulletSoftBody/btSoftBodyHelpers.h>
#include <BulletSoftBody/btSoftRigidDynamicsWorld.h>
#include <BulletSoftBody/btSoftBodyRigidBodyCollisionConfiguration.h>
#include <BulletSoftBody/btSoftBody.h>
#include <btBulletDynamicsCommon.h>

#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

// ─────────────────────────────────────────────────────
//  Simulation constants
// ─────────────────────────────────────────────────────
static constexpr int   NX        = 36;
static constexpr int   NY        = 18;
static constexpr float AX        = 0.70f;
static constexpr float BX        = 0.22f;
static constexpr float CX        = 0.10f;
static constexpr float MASS_TOT  = 2.0f;
static constexpr float SPH_R     = 0.12f;
static constexpr float SPH_MASS  = 0.5f;
static constexpr float PI_F      = 3.14159265358979f;
static constexpr int   WIN_W     = 1280;
static constexpr int   WIN_H     = 720;

// pillow spacing along Z
static constexpr int   N_PILLOWS = 3;
static constexpr float PILLOW_Z_OFFSETS[N_PILLOWS] = { -0.55f, 0.0f, 0.55f };
static const char*     PILLOW_TEX_FILES[N_PILLOWS]  = { "nakiri.jpg", "i.jpg", "GOODS-04610369.jpg" };

// ─────────────────────────────────────────────────────
//  GLSL shaders
// ─────────────────────────────────────────────────────
static const char* VS_SRC = R"glsl(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in vec2 aUV;
uniform mat4 uMVP;
uniform mat4 uM;
uniform mat3 uNM;
out vec3 vPos;
out vec3 vNorm;
out vec2 vUV;
void main(){
    vPos        = vec3(uM * vec4(aPos, 1.0));
    vNorm       = uNM * aNorm;
    vUV         = aUV;
    gl_Position = uMVP * vec4(aPos, 1.0);
}
)glsl";

static const char* FS_SRC = R"glsl(
#version 330 core
in  vec3 vPos;
in  vec3 vNorm;
in  vec2 vUV;
out vec4 fragColor;
uniform vec3      uColor;
uniform vec3      uL0;
uniform vec3      uL1;
uniform vec3      uEye;
uniform sampler2D uTex;
uniform int       uHasTex;
void main(){
    vec3 n  = normalize(gl_FrontFacing ? vNorm : -vNorm);
    vec3 l0 = normalize(uL0 - vPos);
    vec3 l1 = normalize(uL1 - vPos);
    float d0 = max(dot(n, l0), 0.0);
    float d1 = max(dot(n, l1), 0.0) * 0.5;
    vec3 vd  = normalize(uEye - vPos);
    float sp = pow(max(dot(reflect(-l0, n), vd), 0.0), 32.0);
    vec3 base = (uHasTex != 0) ? texture(uTex, vUV).rgb : uColor;
    vec3 c    = (0.35 + d0 + d1) * base + 0.3 * sp;
    fragColor = vec4(c, 1.0);
}
)glsl";

// ─────────────────────────────────────────────────────
//  Vertex layout
// ─────────────────────────────────────────────────────
struct Vert {
    glm::vec3 pos;
    glm::vec3 norm;
    glm::vec2 uv;
};

// ─────────────────────────────────────────────────────
//  Ellipsoid mesh generation
// ─────────────────────────────────────────────────────
static void buildEllipsoid(std::vector<glm::vec3>& pos,
                            std::vector<unsigned>&  idx,
                            std::vector<glm::vec2>& uvs)
{
    pos.clear(); uvs.clear();
    pos.push_back({0.f, -CX, 0.f});
    uvs.push_back({0.5f, 0.5f});
    for (int i = NY-1; i >= 1; --i) {
        float phi = PI_F * i / NY;
        float sp  = std::sin(phi), cp = std::cos(phi);
        for (int j = 0; j < NX; ++j) {
            float th = 2.f * PI_F * j / NX;
            float x  = AX * sp * std::cos(th);
            float z  = BX * sp * std::sin(th);
            pos.push_back({ x, CX * cp, z });
            uvs.push_back({ 1.f - (z / BX * 0.5f + 0.5f),
                            x / AX * 0.5f + 0.5f });
        }
    }
    pos.push_back({0.f, CX, 0.f});
    uvs.push_back({0.5f, 0.5f});

    idx.clear();
    int nRings = NY - 1;
    int south  = 0;
    int north  = (int)pos.size() - 1;

    for (int j = 0; j < NX; ++j) {
        int jn = (j+1) % NX;
        idx.push_back(south); idx.push_back(1+j); idx.push_back(1+jn);
    }
    for (int r = 0; r < nRings-1; ++r) {
        int base = 1 + r*NX, nb = base + NX;
        for (int j = 0; j < NX; ++j) {
            int jn = (j+1) % NX;
            idx.push_back(base+j);  idx.push_back(nb+j);    idx.push_back(base+jn);
            idx.push_back(base+jn); idx.push_back(nb+j);    idx.push_back(nb+jn);
        }
    }
    int lb = 1 + (nRings-1)*NX;
    for (int j = 0; j < NX; ++j) {
        int jn = (j+1) % NX;
        idx.push_back(north); idx.push_back(lb+jn); idx.push_back(lb+j);
    }
}

static void computeNormals(const std::vector<glm::vec3>& pos,
                            const std::vector<unsigned>&  idx,
                            std::vector<glm::vec3>&       norms)
{
    norms.assign(pos.size(), {0,0,0});
    for (size_t i = 0; i < idx.size(); i += 3) {
        const auto& a = pos[idx[i]];
        const auto& b = pos[idx[i+1]];
        const auto& c = pos[idx[i+2]];
        glm::vec3 n = glm::cross(b-a, c-a);
        norms[idx[i]]   += n;
        norms[idx[i+1]] += n;
        norms[idx[i+2]] += n;
    }
    for (auto& n : norms) {
        float l = glm::length(n);
        if (l > 1e-6f) n /= l;
    }
}

static void buildSphereMesh(int sl, int st,
                             std::vector<Vert>&    verts,
                             std::vector<unsigned>& idx)
{
    verts.clear(); idx.clear();
    for (int i = 0; i <= st; ++i) {
        float phi = PI_F * i / st;
        for (int j = 0; j <= sl; ++j) {
            float th = 2.f * PI_F * j / sl;
            glm::vec3 n = { std::sin(phi)*std::cos(th),
                            std::cos(phi),
                            std::sin(phi)*std::sin(th) };
            verts.push_back({n, n, {0.f, 0.f}});
        }
    }
    for (int i = 0; i < st; ++i) {
        for (int j = 0; j < sl; ++j) {
            unsigned r0 = i*(sl+1)+j, r1 = r0+sl+1;
            idx.push_back(r0);   idx.push_back(r1);   idx.push_back(r0+1);
            idx.push_back(r0+1); idx.push_back(r1);   idx.push_back(r1+1);
        }
    }
}

// ─────────────────────────────────────────────────────
//  OpenGL mesh wrapper
// ─────────────────────────────────────────────────────
struct GlMesh {
    GLuint  vao=0, vbo=0, ebo=0;
    GLsizei count=0;

    void create(const std::vector<Vert>& v, const std::vector<unsigned>& i) {
        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);
        glGenBuffers(1, &ebo);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER,
                     (GLsizeiptr)(v.size()*sizeof(Vert)), v.data(), GL_DYNAMIC_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                     (GLsizeiptr)(i.size()*sizeof(unsigned)), i.data(), GL_STATIC_DRAW);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vert), (void*)0);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vert),
                              (void*)offsetof(Vert, norm));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(Vert),
                              (void*)offsetof(Vert, uv));
        glEnableVertexAttribArray(2);
        glBindVertexArray(0);
        count = (GLsizei)i.size();
    }

    void upload(const std::vector<Vert>& v) {
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferSubData(GL_ARRAY_BUFFER, 0,
                        (GLsizeiptr)(v.size()*sizeof(Vert)), v.data());
    }

    void draw() const {
        glBindVertexArray(vao);
        glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT, nullptr);
        glBindVertexArray(0);
    }
};

// ─────────────────────────────────────────────────────
//  Orbit camera
// ─────────────────────────────────────────────────────
struct Camera {
    float     theta  = 0.8f;
    float     phi    = 0.35f;
    float     dist   = 4.5f;
    glm::vec3 target = {0.f, 0.3f, 0.f};

    glm::vec3 eye() const {
        return target + dist * glm::vec3(
            std::cos(phi)*std::cos(theta),
            std::sin(phi),
            std::cos(phi)*std::sin(theta));
    }
    glm::mat4 view() const { return glm::lookAt(eye(), target, {0,1,0}); }
    glm::mat4 proj(float asp) const {
        return glm::perspective(glm::radians(45.f), asp, 0.01f, 100.f);
    }
} cam;

static bool   g_mouseDown = false;
static double g_prevX = 0, g_prevY = 0;

static void cbMouseBtn(GLFWwindow*, int btn, int act, int) {
    if (btn == GLFW_MOUSE_BUTTON_LEFT)
        g_mouseDown = (act == GLFW_PRESS);
}
static void cbCursor(GLFWwindow*, double x, double y) {
    if (g_mouseDown) {
        cam.theta -= (float)(x - g_prevX) * 0.005f;
        cam.phi   += (float)(y - g_prevY) * 0.005f;
        cam.phi    = glm::clamp(cam.phi, -1.4f, 1.4f);
    }
    g_prevX = x; g_prevY = y;
}
static void cbScroll(GLFWwindow*, double, double dy) {
    cam.dist = glm::clamp(cam.dist - (float)dy * 0.15f, 0.5f, 20.f);
}

// ─────────────────────────────────────────────────────
//  Bullet physics
// ─────────────────────────────────────────────────────
struct Physics {
    btSoftBodyRigidBodyCollisionConfiguration* cfg  = nullptr;
    btCollisionDispatcher*                     dis  = nullptr;
    btDbvtBroadphase*                          bp   = nullptr;
    btSequentialImpulseConstraintSolver*       sol  = nullptr;
    btSoftRigidDynamicsWorld*                  wld  = nullptr;
    btSoftBodyWorldInfo                        sbi  {};
    btSoftBody*                                pillows[N_PILLOWS] = {};
    std::vector<btRigidBody*>                  spheres;
    static constexpr int                       MAX_SPHERES = 20;

    void init(const std::vector<glm::vec3>& vpos,
              const std::vector<unsigned>&  vidx)
    {
        cfg = new btSoftBodyRigidBodyCollisionConfiguration();
        dis = new btCollisionDispatcher(cfg);
        bp  = new btDbvtBroadphase();
        sol = new btSequentialImpulseConstraintSolver();
        wld = new btSoftRigidDynamicsWorld(dis, bp, sol, cfg);
        wld->setGravity({0.f, -9.8f, 0.f});

        sbi.m_broadphase  = bp;
        sbi.m_dispatcher  = dis;
        sbi.m_gravity     = {0.f, -9.8f, 0.f};
        sbi.air_density   = 1.2f;
        sbi.water_density = 0.f;
        sbi.water_offset  = 0.f;
        sbi.water_normal  = {0.f, 0.f, 0.f};
        sbi.m_sparsesdf.Initialize();

        // Ground plane (static)
        {
            auto* shape = new btStaticPlaneShape({0,1,0}, 0);
            auto* state = new btDefaultMotionState(btTransform::getIdentity());
            btRigidBody::btRigidBodyConstructionInfo ci(0.f, state, shape);
            auto* rb = new btRigidBody(ci);
            rb->setRestitution(0.2f);
            rb->setFriction(0.8f);
            wld->addRigidBody(rb);
        }

        // Precompute base index buffer (shared by all pillows)
        std::vector<int> bi;
        bi.reserve(vidx.size());
        for (auto i : vidx) bi.push_back((int)i);

        // Create N_PILLOWS soft bodies at different Z offsets
        for (int k = 0; k < N_PILLOWS; ++k) {
            float zOff = PILLOW_Z_OFFSETS[k];

            std::vector<btScalar> bv;
            bv.reserve(vpos.size() * 3);
            for (const auto& p : vpos) {
                bv.push_back((btScalar)p.x);
                bv.push_back((btScalar)(p.y + 0.55f));
                bv.push_back((btScalar)(p.z + zOff));
            }

            btSoftBody* pl = btSoftBodyHelpers::CreateFromTriMesh(
                sbi, bv.data(), bi.data(), (int)(bi.size() / 3), false);

            btSoftBody::Material* mat = pl->m_materials[0];
            mat->m_kLST = 0.05f;
            mat->m_kAST = 0.01f;
            mat->m_kVST = 0.05f;

            pl->m_cfg.kDP         = 0.05f;
            pl->m_cfg.kPR         = 0.2f;
            pl->m_cfg.kDF         = 0.2f;
            pl->m_cfg.kCHR        = 0.3f;
            pl->m_cfg.piterations = 4;
            pl->m_cfg.viterations = 2;
            pl->m_cfg.collisions  = btSoftBody::fCollision::SDF_RS
                                  | btSoftBody::fCollision::VF_SS;

            pl->generateBendingConstraints(2, mat);

            {
                btSoftBody::Material* intMat = pl->appendMaterial();
                intMat->m_kLST = 0.01f;
                intMat->m_kAST = 0.0f;
                intMat->m_kVST = 0.0f;

                const int nRings = NY - 1;
                for (int r = 0; r < nRings / 2; ++r) {
                    int south_base = 1 + r * NX;
                    int north_base = 1 + (nRings - 1 - r) * NX;
                    for (int j = 0; j < NX; ++j)
                        pl->appendLink(south_base + j, north_base + j, intMat);
                }
                pl->appendLink(0, (int)pl->m_nodes.size() - 1, intMat);
            }

            pl->setTotalMass(MASS_TOT, false);
            pl->setPose(true, false);
            wld->addSoftBody(pl);
            pl->getCollisionShape()->setMargin(0.01f);

            pillows[k] = pl;
        }

    }

    void spawnSphere(float x, float z) {
        // Remove oldest sphere if at cap
        if ((int)spheres.size() >= MAX_SPHERES) {
            btRigidBody* old = spheres.front();
            wld->removeRigidBody(old);
            delete old->getMotionState();
            delete old->getCollisionShape();
            delete old;
            spheres.erase(spheres.begin());
        }

        auto* shape = new btSphereShape(SPH_R);
        btVector3 inertia(0,0,0);
        shape->calculateLocalInertia(SPH_MASS, inertia);
        btTransform t;
        t.setIdentity();
        t.setOrigin({x, 2.0f, z});
        auto* state = new btDefaultMotionState(t);
        btRigidBody::btRigidBodyConstructionInfo ci(SPH_MASS, state, shape, inertia);
        auto* rb = new btRigidBody(ci);
        rb->setRestitution(0.4f);
        rb->setFriction(0.5f);
        wld->addRigidBody(rb);
        spheres.push_back(rb);
    }

    void step(float dt) {
        wld->stepSimulation(dt, 10, 1e-3f);
    }
};

// ─────────────────────────────────────────────────────
//  Shader helpers
// ─────────────────────────────────────────────────────
static GLuint compileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512]; glGetShaderInfoLog(s, 512, nullptr, log);
        throw std::runtime_error(std::string("Shader compile error:\n") + log);
    }
    return s;
}

static GLuint linkProgram(const char* vs, const char* fs) {
    GLuint v = compileShader(GL_VERTEX_SHADER,   vs);
    GLuint f = compileShader(GL_FRAGMENT_SHADER, fs);
    GLuint p = glCreateProgram();
    glAttachShader(p, v); glAttachShader(p, f);
    glLinkProgram(p);
    GLint ok; glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512]; glGetProgramInfoLog(p, 512, nullptr, log);
        throw std::runtime_error(std::string("Link error:\n") + log);
    }
    glDeleteShader(v); glDeleteShader(f);
    return p;
}

static GLuint loadTexture(const char* path) {
    int w, h, ch;
    unsigned char* data = stbi_load(path, &w, &h, &ch, 4);
    if (!data) {
        std::cerr << "Warning: " << path << " not found\n";
        return 0;
    }
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data);
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    stbi_image_free(data);
    std::cout << path << " loaded: " << w << "x" << h << "\n";
    return tex;
}

// ─────────────────────────────────────────────────────
//  Main
// ─────────────────────────────────────────────────────
int main()
{
    // ── GLFW / OpenGL init ──────────────────────────
    if (!glfwInit()) { std::cerr << "GLFW init failed\n"; return 1; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SAMPLES, 4);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);

    GLFWwindow* win = glfwCreateWindow(WIN_W, WIN_H,
        "Dakimakura Soft Body (Bullet)", nullptr, nullptr);
    if (!win) { glfwTerminate(); std::cerr << "Window failed\n"; return 1; }
    glfwMakeContextCurrent(win);
    glfwSwapInterval(1);
    glfwSetMouseButtonCallback(win, cbMouseBtn);
    glfwSetCursorPosCallback(win,  cbCursor);
    glfwSetScrollCallback(win,     cbScroll);

    if (glewInit() != GLEW_OK) { std::cerr << "GLEW init failed\n"; return 1; }

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_MULTISAMPLE);
    glDisable(GL_CULL_FACE);
    glClearColor(0.15f, 0.15f, 0.18f, 1.f);

    GLuint prog = linkProgram(VS_SRC, FS_SRC);

    // ── Mesh template ───────────────────────────────
    std::vector<glm::vec3> ellipsoidPos;
    std::vector<unsigned>  ellipsoidIdx;
    std::vector<glm::vec2> ellipsoidUVs;
    buildEllipsoid(ellipsoidPos, ellipsoidIdx, ellipsoidUVs);
    const int nVerts = (int)ellipsoidPos.size();

    std::vector<glm::vec3> normals;
    computeNormals(ellipsoidPos, ellipsoidIdx, normals);

    // One mesh + vertex buffer per pillow
    GlMesh               pillowMesh[N_PILLOWS];
    std::vector<Vert>    pillowVerts[N_PILLOWS];
    for (int k = 0; k < N_PILLOWS; ++k) {
        float zOff = PILLOW_Z_OFFSETS[k];
        pillowVerts[k].resize(nVerts);
        for (int i = 0; i < nVerts; ++i)
            pillowVerts[k][i] = { ellipsoidPos[i] + glm::vec3(0.f, 0.55f, zOff),
                                  normals[i], ellipsoidUVs[i] };
        pillowMesh[k].create(pillowVerts[k], ellipsoidIdx);
    }

    GlMesh sphMesh, gndMesh;
    {
        std::vector<Vert>    sv;
        std::vector<unsigned> si;
        buildSphereMesh(24, 16, sv, si);
        sphMesh.create(sv, si);
    }
    {
        glm::vec3 gn = {0,1,0};
        float gs = 5.f;
        std::vector<Vert> gv = {
            {{-gs,0,-gs},gn,{0,0}}, {{ gs,0,-gs},gn,{0,0}},
            {{ gs,0, gs},gn,{0,0}}, {{-gs,0, gs},gn,{0,0}}
        };
        std::vector<unsigned> gi = {0,1,2, 0,2,3};
        gndMesh.create(gv, gi);
    }

    // ── Physics ─────────────────────────────────────
    Physics phys;
    phys.init(ellipsoidPos, ellipsoidIdx);

    for (int k = 0; k < N_PILLOWS; ++k) {
        if ((int)phys.pillows[k]->m_nodes.size() != nVerts)
            std::cerr << "Warning: pillow[" << k << "] node count mismatch\n";
    }

    // ── Textures ────────────────────────────────────
    stbi_set_flip_vertically_on_load(true);
    GLuint texPillow[N_PILLOWS] = {};
    for (int k = 0; k < N_PILLOWS; ++k)
        texPillow[k] = loadTexture(PILLOW_TEX_FILES[k]);

    // ── Uniform locations ───────────────────────────
    GLint uMVP    = glGetUniformLocation(prog, "uMVP");
    GLint uM      = glGetUniformLocation(prog, "uM");
    GLint uNM     = glGetUniformLocation(prog, "uNM");
    GLint uColor  = glGetUniformLocation(prog, "uColor");
    GLint uL0     = glGetUniformLocation(prog, "uL0");
    GLint uL1     = glGetUniformLocation(prog, "uL1");
    GLint uEye    = glGetUniformLocation(prog, "uEye");
    GLint uHasTex = glGetUniformLocation(prog, "uHasTex");
    GLint uTexLoc = glGetUniformLocation(prog, "uTex");

    glUseProgram(prog);
    glUniform1i(uTexLoc, 0);

    const glm::vec3 light0 = {  2.f,  3.f,  2.f };
    const glm::vec3 light1 = { -2.f,  2.f, -1.f };

    auto drawMesh = [&](const glm::mat4& M, glm::vec3 col, GlMesh& mesh) {
        float     asp = (float)WIN_W / WIN_H;
        glm::mat4 MVP = cam.proj(asp) * cam.view() * M;
        glm::mat3 NM  = glm::mat3(glm::transpose(glm::inverse(M)));
        glUniformMatrix4fv(uMVP, 1, GL_FALSE, glm::value_ptr(MVP));
        glUniformMatrix4fv(uM,   1, GL_FALSE, glm::value_ptr(M));
        glUniformMatrix3fv(uNM,  1, GL_FALSE, glm::value_ptr(NM));
        glUniform3fv(uColor, 1, glm::value_ptr(col));
        mesh.draw();
    };

    std::cout <<
        "============================================\n"
        "  Dakimakura Soft Body  (Bullet / OpenGL)\n"
        "============================================\n"
        "  LMB drag : rotate camera\n"
        "  Scroll   : zoom\n"
        "  ESC      : quit\n"
        "============================================\n";

    // ── Ball spawner ────────────────────────────────
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> distX(-AX * 0.8f, AX * 0.8f);
    // Z range covers all 3 pillows
    std::uniform_real_distribution<float> distZ(PILLOW_Z_OFFSETS[0] - BX * 0.5f,
                                                 PILLOW_Z_OFFSETS[N_PILLOWS-1] + BX * 0.5f);
    constexpr float SPAWN_INTERVAL = 0.8f;   // seconds between spawns
    double spawnTimer = 0.0;
    phys.spawnSphere(0.3f, 0.f);             // first ball immediately

    // ── Main loop ───────────────────────────────────
    double prevTime = glfwGetTime();
    while (!glfwWindowShouldClose(win)) {
        if (glfwGetKey(win, GLFW_KEY_ESCAPE) == GLFW_PRESS)
            glfwSetWindowShouldClose(win, GLFW_TRUE);

        double now = glfwGetTime();
        float  dt  = (float)(now - prevTime);
        prevTime   = now;

        spawnTimer += dt;
        if (spawnTimer >= SPAWN_INTERVAL) {
            spawnTimer -= SPAWN_INTERVAL;
            phys.spawnSphere(distX(rng), distZ(rng));
        }

        phys.step(std::min(dt, 0.05f));

        // Update GPU vertex buffers from simulation
        for (int k = 0; k < N_PILLOWS; ++k) {
            const int nNodes = std::min((int)phys.pillows[k]->m_nodes.size(), nVerts);
            std::vector<glm::vec3> simPos(nVerts);
            for (int i = 0; i < nNodes; ++i) {
                const auto& nd = phys.pillows[k]->m_nodes[i];
                simPos[i] = { (float)nd.m_x.x(), (float)nd.m_x.y(), (float)nd.m_x.z() };
            }
            computeNormals(simPos, ellipsoidIdx, normals);
            for (int i = 0; i < nVerts; ++i)
                pillowVerts[k][i] = { simPos[i], normals[i], ellipsoidUVs[i] };
            pillowMesh[k].upload(pillowVerts[k]);
        }

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glUseProgram(prog);
        glUniform1i(uHasTex, 0);

        glm::vec3 eyePos = cam.eye();
        glUniform3fv(uL0,  1, glm::value_ptr(light0));
        glUniform3fv(uL1,  1, glm::value_ptr(light1));
        glUniform3fv(uEye, 1, glm::value_ptr(eyePos));

        // Ground
        drawMesh(glm::mat4(1.f), {0.30f, 0.30f, 0.32f}, gndMesh);

        // 3 pillows
        for (int k = 0; k < N_PILLOWS; ++k) {
            if (texPillow[k]) {
                glActiveTexture(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, texPillow[k]);
                glUniform1i(uHasTex, 1);
            } else {
                glUniform1i(uHasTex, 0);
            }
            drawMesh(glm::mat4(1.f), {1.00f, 0.78f, 0.85f}, pillowMesh[k]);
        }
        glBindTexture(GL_TEXTURE_2D, 0);
        glUniform1i(uHasTex, 0);

        // Spheres
        for (auto* rb : phys.spheres) {
            btTransform t;
            rb->getMotionState()->getWorldTransform(t);
            const btVector3& o = t.getOrigin();
            glm::mat4 sM = glm::scale(
                glm::translate(glm::mat4(1.f),
                               {(float)o.x(), (float)o.y(), (float)o.z()}),
                glm::vec3(SPH_R));
            drawMesh(sM, {0.35f, 0.55f, 0.95f}, sphMesh);
        }

        glfwSwapBuffers(win);
        glfwPollEvents();
    }

    glfwDestroyWindow(win);
    glfwTerminate();
    return 0;
}
