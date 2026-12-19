import java.net.URI
import java.security.MessageDigest
import java.util.Properties
import java.util.zip.ZipFile

plugins { `java-library` }

group = "org.measly"
version = "0.1.0-SNAPSHOT"

java { toolchain { languageVersion = JavaLanguageVersion.of(25) } }

repositories { mavenCentral() }

dependencies {
    compileOnly(libs.djl.api)
    compileOnly(libs.slf4j.api)

    testImplementation(libs.djl.api)
    testImplementation(platform(libs.junit.bom))
    testImplementation(libs.junit.jupiter)
    testRuntimeOnly(libs.junit.platform.launcher)
    testRuntimeOnly(libs.slf4j.simple)
}

/** Downloads one pinned file and refuses to produce it unless the SHA-256 matches. */
@CacheableTask
abstract class FetchPinned : DefaultTask() {
    @get:Input abstract val url: Property<String>
    @get:Input abstract val sha256: Property<String>
    @get:Input abstract val fileName: Property<String>
    @get:Input abstract val resourceDir: Property<String>
    @get:OutputDirectory abstract val outputDir: DirectoryProperty

    @TaskAction
    fun fetch() {
        val bytes = URI(url.get()).toURL().openStream().use { it.readBytes() }
        val actual = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        check(actual == sha256.get()) { "SHA-256 mismatch for ${url.get()}: expected ${sha256.get()}, got $actual" }
        val target = outputDir.get().asFile.resolve("${resourceDir.get()}/${fileName.get()}")
        target.parentFile.mkdirs()
        target.writeBytes(bytes)
    }
}

/** Gathers the license notices for the platform jars, and fails if a component has none. */
@CacheableTask
abstract class CollectNotices : DefaultTask() {
    @get:InputFiles @get:PathSensitive(PathSensitivity.RELATIVE) abstract val androidPackage: ConfigurableFileCollection
    @get:InputFiles @get:PathSensitive(PathSensitivity.RELATIVE) abstract val libraries: ConfigurableFileCollection
    @get:InputDirectory @get:PathSensitive(PathSensitivity.RELATIVE) abstract val ownNotices: DirectoryProperty
    @get:OutputDirectory abstract val outputDir: DirectoryProperty

    @TaskAction
    fun collect() {
        val out = outputDir.get().asFile
        out.deleteRecursively()
        ownNotices.get().asFile.copyRecursively(out)
        ZipFile(androidPackage.asFileTree.singleFile).use { zip ->
            for (name in listOf("LICENSE", "THIRD_PARTY_NOTICE.txt")) {
                val entry = checkNotNull(zip.getEntry(name)) { "Google's Android package no longer contains $name" }
                out.resolve(name).writeBytes(zip.getInputStream(entry).use { it.readBytes() })
            }
        }

        val components = Properties().apply { out.resolve("components.properties").inputStream().use { load(it) } }
        val headings = out.resolve("THIRD_PARTY_NOTICE.txt").readLines().toSet()
        val missing = components.filterValues { "$it:" !in headings && !out.resolve("$it").isFile }
        check(missing.isEmpty()) { "No notice found for these entries in notices/components.properties: $missing" }

        val sourcePath = Regex("third_party[/\\\\]([a-z0-9_]+)[/\\\\]")
        for (library in libraries.asFileTree) {
            val found = sourcePath.findAll(library.readText(Charsets.ISO_8859_1)).map { it.groupValues[1] }.toSortedSet()
            check(found.isNotEmpty()) { "$library no longer contains source paths, so new components cannot be detected" }
            val unknown = found - components.stringPropertyNames()
            check(unknown.isEmpty()) { "$library contains components missing from notices/components.properties: $unknown" }
        }
    }
}

val pins = Properties().apply { file("litert-binaries.properties").inputStream().use { load(it) } }
val litertVersion = pins.getProperty("version")!!
val platforms = pins.stringPropertyNames().filter { it.endsWith(".path") }.map { it.removeSuffix(".path") }.sorted()

val fetchTasks = platforms.associateWith { platform ->
    val path = pins.getProperty("$platform.path")!!
    tasks.register<FetchPinned>("fetchLiteRt-$platform") {
        group = "litert"
        description = "Downloads and verifies LiteRT $litertVersion for $platform."
        url = "${pins.getProperty("baseUrl")}/$litertVersion/$path"
        sha256 = pins.getProperty("$platform.sha256")!!
        fileName = path.substringAfterLast('/')
        resourceDir = "native/$platform"
        outputDir = layout.buildDirectory.dir("litert/$platform")
    }
}

val fetchNotices = tasks.register<FetchPinned>("fetchLiteRtNotices") {
    group = "litert"
    description = "Downloads and verifies the LiteRT $litertVersion package that contains Google's license notices."
    url = pins.getProperty("notices.url")!!.also {
        check("/$litertVersion/" in it) { "notices.url in litert-binaries.properties is not for LiteRT $litertVersion" }
    }
    sha256 = pins.getProperty("notices.sha256")!!
    fileName = "litert.aar"
    resourceDir = "."
    outputDir = layout.buildDirectory.dir("litert-notices/package")
}

val collectNotices = tasks.register<CollectNotices>("collectNotices") {
    group = "litert"
    description = "Gathers the license notices for the platform jars."
    androidPackage.from(fetchNotices)
    libraries.from(fetchTasks.values)
    ownNotices = layout.projectDirectory.dir("notices")
    outputDir = layout.buildDirectory.dir("litert-notices/collected")
}

// One jar per platform holding only Google's file and its notices, so the main jar stays pure Java.
val nativeJars = platforms.map { platform ->
    tasks.register<Jar>("nativeJar-$platform") {
        group = "litert"
        archiveClassifier = platform
        from(fetchTasks.getValue(platform))
        from(collectNotices) { into("META-INF/licenses/litert") }
        manifest { attributes("LiteRT-Version" to litertVersion, "LiteRT-SHA-256" to pins.getProperty("$platform.sha256")) }
    }
}
tasks.register("nativeJars") { group = "litert"; dependsOn(nativeJars) }

tasks.jar { from("LICENSE") { into("META-INF") } }

tasks.processResources {
    inputs.property("litertVersion", litertVersion)
    val v = litertVersion
    filesMatching("**/litert-engine.properties") { expand("litertVersion" to v) }
}

val hostPlatform = run {
    val os = System.getProperty("os.name").lowercase()
    val arm = System.getProperty("os.arch") in listOf("aarch64", "arm64")
    when {
        os.startsWith("mac") && arm -> "macos-arm64"
        os.contains("linux") -> if (arm) "linux-aarch64" else "linux-x86_64"
        os.contains("windows") && !arm -> "windows-x86_64"
        else -> null
    }
}

tasks.withType<JavaCompile>().configureEach { options.compilerArgs.addAll(listOf("-Xlint:all,-processing,-serial,-restricted", "-Werror")) }

tasks.test {
    useJUnitPlatform()
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    hostPlatform?.let { classpath += files(fetchTasks.getValue(it)) }
    inputs.property("litertLibraryPath", providers.environmentVariable("LITERT_LIBRARY_PATH").orElse(""))
    // Optional real-model check: a directory of <name>.tflite + <name>.in.bin + <name>.ref.bin (see BigModelTest).
    val big = providers.gradleProperty("bigModels").orElse("")
    inputs.property("bigModels", big)
    systemProperty("litert.bigModels", big.get())
    testLogging { events("passed", "failed", "skipped"); exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL }
}

// Runtime classpath as plain files, for running outside Gradle.
tasks.register<Sync>("installLibs") {
    group = "litert"
    from(tasks.jar, configurations.testRuntimeClasspath.map { c -> c.filter { it.name.endsWith(".jar") } })
    into(layout.buildDirectory.dir("libs-all"))
}
