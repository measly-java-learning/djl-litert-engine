Licenses for the LiteRT library in this jar
===========================================

The library under native/ is Google's prebuilt LiteRT runtime, unmodified. Google's licensing information for it:

LICENSE                  LiteRT's license (Apache-2.0), with the notice for code derived from Caffe.
THIRD_PARTY_NOTICE.txt   Google's third-party notices.

Google publishes no notices next to its desktop libraries. Both files come, unmodified, from Google's Android package of
the same LiteRT version (com.google.ai.edge.litert:litert on Google's Maven repository).

THIRD_PARTY_NOTICE.txt lists much more than this library contains, such as AndroidX, Kotlin and gRPC. A license appearing
there, including the GPL, does not mean that this library contains code under it. components.properties lists the components
that were identified in this library, and where the notice for each one is.

Two of those are missing from Google's file, so their licenses are added here:

farmhash.txt             FarmHash (MIT)
libunwind.txt            libunwind (MIT), Linux only

Eigen is licensed under the Mozilla Public License 2.0. Its source code is available from https://gitlab.com/libeigen/eigen
